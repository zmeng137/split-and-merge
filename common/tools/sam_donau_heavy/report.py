#!/usr/bin/env python3
from pathlib import Path
from tools.sam_donau_heavy.driver import report
if __name__ == '__main__':
    root=Path(__file__).resolve().parent
    attempt=Path((root/'prepared-heavy54.txt').read_text().strip())
    report(attempt)
