"""Build a synthetic byte-level BPE fixture without downloading model assets."""

import json
from pathlib import Path
import sys


def main(directory):
    # GPT-2's byte-to-Unicode vocabulary preserves printable Latin-1 bytes.
    printable = {*range(33, 127), *range(161, 173), *range(174, 256)}
    extras = iter(range(256, 512))
    symbols = [chr(byte if byte in printable else next(extras)) for byte in range(256)]
    vocab = {symbol: byte for byte, symbol in enumerate(symbols)}
    vocab['hi'] = 256
    controls = {'<|endoftext|>': 50257, '<|startoftranscript|>': 50258,
                '<|en|>': 50259, '<|zh|>': 50260, '<|ja|>': 50266, '<|transcribe|>': 50360,
                '<|startofprev|>': 50362, '<|notimestamps|>': 50364, '<|0.00|>': 50365}
    config = {'max_length': 448, 'eos_token_id': 50257, 'no_timestamps_token_id': 50364,
              'lang_to_id': {'<|en|>': 50259, '<|zh|>': 50260, '<|ja|>': 50266},
              'suppress_tokens': [], 'begin_suppress_tokens': [ord('!')]}
    for file, data in [('vocab', vocab), ('added_tokens', controls), ('generation_config', config),
                       ('bad_config', {**config, 'lang_to_id': {'<|en|>': 50266}})]:
        (directory / f'{file}.json').write_text(json.dumps(data), encoding='utf-8')
    (directory / 'merges.txt').write_text('#version: 0.2\nh i\n', encoding='utf-8')
    for name, token_ids in [('tokenizer', controls), ('wrong-tokenizer', {**controls, '<|zh|>': 50259})]:
        (directory / f'{name}.json').write_text(
            json.dumps({'model': {'vocab': vocab}, 'added_tokens': [
                {'content': token, 'id': token_id} for token, token_id in token_ids.items()
            ]}), encoding='utf-8'
        )

    v2 = directory / 'v2'
    v2.mkdir()
    for file in ['vocab.json', 'merges.txt']:
        (v2 / file).write_bytes((directory / file).read_bytes())
    v2_controls = {token: token_id - (token_id >= 50360) for token, token_id in controls.items()}
    v2_controls['<|30.00|>'] = 51864
    (v2 / 'added_tokens.json').write_text(json.dumps(v2_controls), encoding='utf-8')
    (v2 / 'generation_config.json').write_text(
        json.dumps({**config, 'no_timestamps_token_id': 50363}), encoding='utf-8'
    )


if __name__ == '__main__':
    main(Path(sys.argv[1]))
