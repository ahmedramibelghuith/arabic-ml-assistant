"""Scan every local Git object, including unreachable objects, without printing secrets."""
import re
import subprocess

PATTERNS = {
    'Google API key': re.compile(rb'AIza[0-9A-Za-z_-]{20,}'),
    'Hugging Face token': re.compile(rb'hf_[A-Za-z0-9]{20,}'),
    'AWS access key ID': re.compile(rb'AKIA[0-9A-Z]{16}'),
    'private key': re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
}


def scan_history():
    object_ids = subprocess.check_output([
        'git', 'cat-file', '--batch-all-objects', '--batch-check=%(objectname)'
    ]).splitlines()
    process = subprocess.Popen(['git', 'cat-file', '--batch'], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    findings = {name: 0 for name in PATTERNS}
    try:
        for object_id in object_ids:
            process.stdin.write(object_id + b'\n')
            process.stdin.flush()
            header = process.stdout.readline().split()
            if len(header) != 3:
                raise RuntimeError('Unexpected Git object response')
            body = process.stdout.read(int(header[2]))
            process.stdout.read(1)
            for name, pattern in PATTERNS.items():
                findings[name] += len(pattern.findall(body))
    finally:
        process.stdin.close()
        process.stdout.close()
        process.wait()
    if process.returncode:
        raise RuntimeError('Git object scan failed')
    findings = {name: count for name, count in findings.items() if count}
    if findings:
        raise SystemExit('Credential patterns found: ' + str(findings))
    print(f'Scanned {len(object_ids)} local Git objects: no supported credential patterns found')


if __name__ == '__main__':
    scan_history()
