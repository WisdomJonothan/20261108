"""Reserve the next frozen MuSiQue cohort for the text exchange experiment."""

import sys

import prepare_head_release_transfer as reserve


if __name__ == '__main__':
    reserve.DESIGN['musique'] = (224, 32, ('2-hop', '3-hop', '4-hop'), 21100, 'musique-dev.jsonl')
    sys.argv.extend(('--dataset', 'musique'))
    reserve.main()
