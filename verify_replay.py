from pathlib import Path
import hashlib
root = Path(__file__).resolve().parent
names = ('article_seed42','leave_pattern_out','negative_control','pattern_audit','runs','seed42_predictions','summary')
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
passed = True
for name in names:
    archived = root / 'data' / (name + '.csv')
    replay = root / 'original-benchmark' / 'results' / (name + '.csv')
    match = archived.is_file() and replay.is_file() and digest(archived) == digest(replay)
    print(name + '.csv', 'MATCH' if match else 'DIFFERENT OR MISSING')
    passed &= match
raise SystemExit(0 if passed else 1)
