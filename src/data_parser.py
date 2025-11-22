import os
import re
from typing import Tuple, List, Dict
import numpy as np
import librosa

PATH = 'data/pr_lab2_data/digits/'

WORD2NUM = {
    'zero': 0,
    'one': 1,
    'two': 2,
    'three': 3,
    'four': 4,
    'five': 5,
    'six': 6,
    'seven': 7,
    'eight': 8,
    'nine': 9
}

FILENAME_REGEX = re.compile(r'^(zero|one|two|three|four|five|six|seven|eight|nine)(\d+)\.wav$', re.IGNORECASE)

def parse_file_name(file_name: str)  -> Tuple[str, int]:
    match = FILENAME_REGEX.match(file_name)
    if not match:
        raise ValueError(f'Invalid file name: {file_name}')
    word, speaker = match.groups()
    return word.lower(), int(speaker)

def get_file_contents(file_path: str) -> np.ndarray:
    samples, _ = librosa.load(file_path, sr=16000)
    return samples


def parse_file(file_name: str) -> Tuple[List[float],int,int]:
    (digit, speaker) = parse_file_name(file_name)

    samples = get_file_contents(PATH+file_name)

    return [samples, WORD2NUM[digit],int(speaker)]


def parse_data() -> Dict[str, List]:
    file_names = [f for f in os.listdir(PATH) if f.lower().endswith('.wav')]
    d = {
        'samples': [],
        'digits': [],
        'speakers': []
    }
    for fn in file_names:
        (sa,di,sp) = parse_file(fn)
        d['samples'].append(sa)
        d['digits'].append(di)
        d['speakers'].append(sp)
    return d
