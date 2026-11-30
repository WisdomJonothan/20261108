"""Fit fixed-budget exchange models using state components orthogonal to a scalar head."""

from collections import Counter
import hashlib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.extmath import randomized_svd

from replay_head_release import held_features
from replay_independent_evidence_tail import digest, file_digest, read
from replay_same_ten_discount import DISCOUNTS


PAIR_VIEWS = ('score_pair', 'full_pair', 'null_pair', 'shuffled_pair')
CENTERED_VIEWS = ('global_centered_pair', 'within_pair', 'within_shuffled_pair')


def key(row):
    return row['domain'], row['qid']


def state_bank(path):
    metadata = read(path)
    if digest(metadata['rows']) != metadata['row_sha256']:
        raise ValueError('The state metadata changed')
    source = path.with_suffix('.npz')
    if file_digest(source) != metadata['states_sha256']:
        raise ValueError('The stored state matrix changed')
    with np.load(source, allow_pickle=False) as arrays:
        hidden = arrays['hidden'].astype(np.float64)
        weight = arrays['classifier_weight'].astype(np.float64)
    if list(hidden.shape) != metadata['state_shape'] or hidden.shape[0] != 10*len(metadata['rows']):
        raise ValueError('The matrix dimensions differ from the document manifest')
    rows = {key(r): hidden[10*i:10*(i+1)] for i, r in enumerate(metadata['rows'])}
    norm = float(weight @ weight)
    if norm <= 0 or len(rows) != len(metadata['rows']):
        raise ValueError('Invalid classifier or duplicate state row')
    null = {k: h-np.outer(h @ weight/norm, weight) for k, h in rows.items()}
    error = max(float(np.max(abs(h @ weight))) for h in null.values())
    if error > 1e-7:
        raise ValueError('The projected state retains the classifier direction')
    return metadata, {'full': rows, 'null': null}, {
        'null_dot_max': error, 'classifier_norm': norm**.5,
        'classifier_weight_sha256': hashlib.sha256(weight.tobytes()).hexdigest()}


def weighted_pca(x, weights):
    mean = np.average(x, axis=0, weights=weights)
    weighted = (x-mean)*np.sqrt(weights/weights.mean())[:, None]
    _, singular, components = randomized_svd(weighted, n_components=32, n_iter=5, random_state=431)
    return {'mean': mean, 'components': components, 'singular': singular}


def project(x, pca):
    return (x-np.asarray(pca['mean'])) @ np.asarray(pca['components']).T


def shuffle_state(row, states):
    seed = int.from_bytes(hashlib.sha256(('state-swap|'+row['domain']+'|'+row['qid']).encode()).digest()[:8], 'little')
    return states[np.random.default_rng(seed).permutation(10)]


def document_views(row, banks, pcas):
    scalar = held_features(row)[0]
    full = project(banks['full'][key(row)], pcas['full'])
    null = project(banks['null'][key(row)], pcas['null'])
    return {'score_pair': scalar, 'full_pair': np.column_stack((scalar, full)),
            'null_pair': np.column_stack((scalar, null)),
            'shuffled_pair': np.column_stack((scalar, shuffle_state(row, null)))}


def pair_features(x, reverse=False):
    difference = x[1:]-x[0]
    return np.column_stack((-difference if reverse else difference,
                            abs(difference), (x[1:]+x[0])/2))


def classifier(x, labels, weights):
    weights = np.asarray(weights)
    weights /= weights.mean()
    scaler = StandardScaler().fit(x, sample_weight=weights)
    model = LogisticRegression(C=.1, max_iter=1000, tol=1e-8)
    model.fit(scaler.transform(x), labels, sample_weight=weights)
    coef = model.coef_/scaler.scale_[None, :]
    intercept = model.intercept_-coef @ scaler.mean_
    return {'classes': model.classes_.tolist(), 'coef': coef, 'intercept': intercept,
            'iterations': model.n_iter_.tolist()}


def probabilities(x, model):
    scores = x @ np.asarray(model['coef']).T+np.asarray(model['intercept'])
    if model['classes'] == [0, 1]:
        positive = 1/(1+np.exp(-np.clip(scores[:, 0], -700, 700)))
        return np.column_stack((1-positive, positive))
    if model['classes'] != [0, 1, 2]:
        raise ValueError('Expected the three exchange outcomes')
    values = np.exp(scores-scores.max(axis=-1, keepdims=True))
    return values/values.sum(axis=-1, keepdims=True)


def fit(rows, labels, banks):
    domains = Counter(r['domain'] for r in rows)
    weights = np.concatenate([np.full(10, 1/domains[r['domain']]/10) for r in rows])
    pcas = {view: weighted_pca(np.vstack([bank[key(r)] for r in rows]), weights)
            for view, bank in banks.items()}
    examples = {a: [] for a in PAIR_VIEWS}
    pair_labels, pair_weights = [], []
    docs, doc_labels, doc_weights = [], [], []
    for row in rows:
        gold = labels[key(row)]
        relevance = np.array([int(d in gold) for d in row['current']])
        ideal = DISCOUNTS[:min(10, len(gold))].sum()
        balance = 1/domains[row['domain']]/ideal if ideal else 0.
        views = document_views(row, banks, pcas)
        for arm, x in views.items():
            examples[arm].extend((pair_features(x), pair_features(x, reverse=True)))
        target = relevance[1:]-relevance[0]+1
        pair_labels.extend((target, 2-target))
        sample = balance*(DISCOUNTS[0]-DISCOUNTS[1:])
        pair_weights.extend((sample, sample))
        docs.append(views['null_pair'])
        doc_labels.extend(relevance)
        doc_weights.extend([balance/10]*10)
    truth, weight = np.concatenate(pair_labels), np.concatenate(pair_weights)
    models = {a: classifier(np.vstack(x), truth, weight) for a, x in examples.items()}
    models['null_point'] = classifier(np.vstack(docs), doc_labels, doc_weights)
    parameters = {'pcas': pcas, 'models': models, 'fit_questions': len(rows),
                  'fit_topic_sha256': digest([key(r) for r in rows]), 'domains': dict(domains)}
    return parameters


def predict(row, banks, fitted):
    views = document_views(row, banks, fitted['pcas'])
    values = {}
    for arm, x in views.items():
        model = fitted['models'][arm]
        fwd = probabilities(pair_features(x), model)
        rev = probabilities(pair_features(x, reverse=True), model)
        values[arm] = (fwd[:, 2]-fwd[:, 0]+rev[:, 0]-rev[:, 2])/2
    p = probabilities(views['null_pair'], fitted['models']['null_point'])[:, 1]
    values['null_point'] = p[1:]-p[0]
    return values


def centered_views(row, banks, pcas):
    scalar = held_features(row)[0]
    residual = banks['null'][key(row)]
    residual = residual-residual.mean(axis=0)
    global_view = residual @ np.asarray(pcas['global']['components']).T
    within = project(residual, pcas['within'])
    return {'global_centered_pair': np.column_stack((scalar, global_view)),
            'within_pair': np.column_stack((scalar, within)),
            'within_shuffled_pair': np.column_stack((scalar, shuffle_state(row, within)))}


def fit_centered(rows, labels, banks, global_pca):
    domains = Counter(r['domain'] for r in rows)
    weights = np.concatenate([np.full(10, 1/domains[r['domain']]/10) for r in rows])
    centered = [banks['null'][key(r)]-banks['null'][key(r)].mean(axis=0) for r in rows]
    x = np.vstack(centered)
    pcas = {'global': global_pca, 'within': weighted_pca(x, weights)}
    examples = {a: [] for a in CENTERED_VIEWS}
    truth, sample, documents, doc_truth, doc_sample = [], [], [], [], []
    for row in rows:
        gold = labels[key(row)]
        relevance = np.array([int(d in gold) for d in row['current']])
        ideal = DISCOUNTS[:min(10, len(gold))].sum()
        balance = 1/domains[row['domain']]/ideal if ideal else 0.
        views = centered_views(row, banks, pcas)
        for arm, values in views.items():
            examples[arm].extend((pair_features(values), pair_features(values, reverse=True)))
        target = relevance[1:]-relevance[0]+1
        truth.extend((target, 2-target))
        weight = balance*(DISCOUNTS[0]-DISCOUNTS[1:])
        sample.extend((weight, weight))
        documents.append(views['within_pair'])
        doc_truth.extend(relevance)
        doc_sample.extend([balance/10]*10)
    truth, sample = np.concatenate(truth), np.concatenate(sample)
    models = {a: classifier(np.vstack(v), truth, sample) for a, v in examples.items()}
    models['within_point'] = classifier(np.vstack(documents), doc_truth, doc_sample)
    total = np.average((x*x).sum(axis=1), weights=weights)
    retained = {name: float(np.average(((x @ np.asarray(p['components']).T)**2).sum(axis=1),
                                      weights=weights)/total) for name, p in pcas.items()}
    return {'pcas': pcas, 'models': models, 'retained_within_variance': retained,
            'fit_questions': len(rows), 'fit_topic_sha256': digest([key(r) for r in rows])}


def predict_centered(row, banks, fitted):
    views = centered_views(row, banks, fitted['pcas'])
    result = {}
    for arm, x in views.items():
        model = fitted['models'][arm]
        f = probabilities(pair_features(x), model)
        r = probabilities(pair_features(x, reverse=True), model)
        result[arm] = (f[:, 2]-f[:, 0]+r[:, 0]-r[:, 2])/2
    p = probabilities(views['within_pair'], fitted['models']['within_point'])[:, 1]
    result['within_point'] = p[1:]-p[0]
    return result
