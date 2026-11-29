"""Reserve the next 32 MuSiQue-Ans questions in each hop stratum."""

import sys

import prepare_head_release_transfer as reserve


if __name__ == '__main__':
    reserve.DESIGN['musique'] = (192, 32, ('2-hop', '3-hop', '4-hop'), 21100, 'musique-dev.jsonl')
    sys.argv.extend(('--dataset', 'musique'))
    reserve.main()
