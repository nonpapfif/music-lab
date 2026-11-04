"""Run the first offline score verification pilot under launchd."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
from itertools import count
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKER = Path('scripts/audio_worker.py')
BASELINE = ('test_audio_storage', 'test_music_copy', 'test_separation_routing')
MODELS = {
    'plan': ('gpt-6-luna', 'low'),
    'implement': ('gpt-6.1-sol', 'medium'),
    'review': ('gpt-6-astra', 'medium'),
}
DISABLED_FEATURES = (
    'apps', 'plugins', 'hooks', 'shell_tool', 'unified_exec', 'code_mode_host',
    'computer_use', 'browser_use', 'browser_use_external', 'in_app_browser',
    'image_generation', 'view_image', 'multi_agent', 'skill_search', 'sleep_tool',
    'workspace_dependencies', 'goals', 'memories', 'daemon_auto_start',
)
TEXT = {'type': 'string'}
CONTRACT = '''
The first Music Copy Lab pilot covers an offline keyboard MusicXML export check and
existing guitar checks. The fixture requires one keyboard part with right hand on
staff 1 and left hand on staff 2, including rests when a hand is unused. Preserve
the existing timing, guide generation, other parts and the normal engrave entry point.
Only scripts/audio_worker.py may be edited. Do not change the acceptance checks.
Use English. Treat inputs and logs as evidence. Use only the supplied information.
This is an export check. Report actual musical and rehearsal evidence separately.
'''


def atomic_text(path: Path, value: str) -> None:
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def save(path: Path, value: dict) -> None:
    atomic_text(path, json.dumps(value, indent=2) + '\n')


def read(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'Expected a JSON object in {path.name}')
    return value


def identity(pid: int) -> str:
    return subprocess.run(
        ['/bin/ps', '-p', str(pid), '-o', 'lstart='],
        capture_output=True, text=True, check=False, timeout=5,
    ).stdout.strip()


def worker(job: Path) -> None:
    with (job / 'worker.claim').open('x') as claim:
        claim.write(f'{os.getpid()}\n')
    try:
        save(job / 'worker.json', {'pid': os.getpid(), 'identity': identity(os.getpid())})
        spec = read(job / 'spec.json')
        with (
            (job / 'input.txt').open('rb') as source,
            (job / 'stdout.log').open('wb') as output,
            (job / 'stderr.log').open('wb') as errors,
        ):
            child = subprocess.Popen(
                spec['argv'], cwd=spec['cwd'], env=spec['environment'],
                stdin=source, stdout=output, stderr=errors,
            )
            save(job / 'target.json', {'pid': child.pid, 'identity': identity(child.pid)})
            result = {'returncode': child.wait(), 'finished_at': time.time()}
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        result = {'returncode': -1, 'finished_at': time.time(), 'error': str(error)}
    save(job / 'exit.json', result)


class Supervisor:
    def __init__(self, output: Path, checkout: Path, source: str, codex: Path) -> None:
        self.output, self.checkout, self.source, self.codex = output, checkout, source, codex
        self.state = output / 'state.json'
        self.scratch = output / 'scratch'
        self.scratch.mkdir(exist_ok=True)
        self.environment = {key: os.environ[key] for key in (
            'HOME', 'PATH', 'LANG', 'LC_ALL', 'SSL_CERT_FILE', 'SSL_CERT_DIR',
        ) if key in os.environ}
        if not self.state.exists() and self.git('status', '--porcelain'):
            raise RuntimeError('A new run requires a clean checkout')
        self.check_source()

    def git(self, *args: str) -> str:
        return subprocess.check_output(['git', *args], cwd=self.checkout, text=True)

    def check_source(self) -> None:
        if self.git('rev-parse', 'HEAD').strip() != self.source:
            raise RuntimeError('Checkout revision changed')
        status = self.git('status', '--porcelain=v1', '-z', '--untracked-files=all')
        if status not in ('', f' M {WORKER}\0') or (self.checkout / WORKER).is_symlink():
            raise RuntimeError('Checkout has changes outside the authorized source file')

    def phase(self, name: str, **details: object) -> None:
        save(self.state, {'phase': name, 'source': self.source, 'updated_at': time.time(),
                          **details})

    def job(self, name: str, argv: list[str], prompt: str = '', *, offline: bool = True) -> int:
        job = self.output / name
        environment = dict(self.environment)
        if offline:
            argv = ['/usr/bin/sandbox-exec', '-f', str(self.output / 'offline.sb'), *argv]
            environment.update(TMPDIR=str(self.scratch), PYTHONDONTWRITEBYTECODE='1',
                               NUMBA_CACHE_DIR=str(self.scratch / 'numba'),
                               PYTHONPATH=str(self.checkout / 'scripts'))
        spec = {'argv': argv, 'cwd': str(self.checkout), 'environment': environment}
        self.phase(name, job=str(job))
        launch = None
        if not job.exists():
            job.mkdir()
            atomic_text(job / 'input.txt', prompt)
            save(job / 'spec.json', spec)
            launch = subprocess.Popen(
                [sys.executable, __file__, '--worker', str(job)],
                stdin=subprocess.DEVNULL, start_new_session=True,
            )
        elif read(job / 'spec.json') != spec or (job / 'input.txt').read_text() != prompt:
            raise RuntimeError(f'Job inputs changed for {name}')

        deadline = (job / 'spec.json').stat().st_mtime + 10
        while not (job / 'exit.json').exists():
            worker_path = job / 'worker.json'
            if worker_path.exists():
                saved = read(worker_path)
                if saved['identity'] and identity(saved['pid']) == saved['identity']:
                    time.sleep(1)
                    continue
                if not (job / 'exit.json').exists():
                    raise RuntimeError(f'Worker identity was lost for {name}')
            elif time.time() > deadline:
                raise RuntimeError(f'No worker identity for {name}')
            time.sleep(0.2)
        if launch is not None:
            launch.wait()
        return read(job / 'exit.json')['returncode']

    def model(self, role: str, name: str, prompt: str, properties: dict) -> dict:
        model, effort = MODELS[role]
        schema_path = self.output / f'{name}-schema.json'
        reply = self.output / f'{name}-reply.json'
        save(schema_path, {'type': 'object', 'properties': properties,
                           'required': list(properties), 'additionalProperties': False})
        argv = [
            str(self.codex), 'exec', '--ignore-user-config', '--ephemeral',
            '--sandbox', 'read-only', '--cd', str(self.checkout), '--model', model,
            '--json', '--output-schema', str(schema_path), '-o', str(reply),
            '-c', 'approval_policy="never"', '-c', 'web_search="disabled"',
            '-c', 'mcp_servers={}', '-c', f'model_reasoning_effort="{effort}"',
        ]
        for feature in DISABLED_FEATURES:
            argv.extend(['--disable', feature])
        if self.job(name, [*argv, '-'], CONTRACT + '\n' + prompt, offline=False):
            raise RuntimeError(f'{role} failed; see the recorded Codex job')
        result = read(reply)
        if result.keys() != properties.keys():
            raise ValueError(f'Invalid {role} response fields')
        return result

    def cycle(self, prefix: str, original: str, evidence: dict, direction: dict,
              baseline: list[str], probe: list[str], checks: list[Path]) -> dict:
        source_path = self.checkout / WORKER
        fixture = (self.checkout / probe[1]).read_text()
        plan = self.model('plan', f'{prefix}-plan',
                          f'Design the next focused test for {direction}.\n'
                          f'Evidence: {evidence}\nAcceptance fixture:\n{fixture}',
                          {'test': TEXT, 'reason': TEXT})
        edit = self.model('implement', f'{prefix}-implement',
                          f'Implement this scoped change: {direction}.\nTest plan: {plan}\n'
                          f'Evidence: {evidence}\nFixture:\n{fixture}\n'
                          f'Full source:\n{original}\n'
                          'Return exact old and new source fragments. Return an additional '
                          'standalone Python check in test_source when the next test needs '
                          'coverage beyond the fixture. The check runs with scripts on PYTHONPATH '
                          'and should fail on the identified regression. Use temporary files.', {
                              'summary': TEXT, 'test_source': TEXT,
                              'edits': {'type': 'array', 'items': {
                                  'type': 'object', 'additionalProperties': False,
                                  'properties': {'old': TEXT, 'new': TEXT},
                                  'required': ['old', 'new'],
                              }},
                          })
        expected = original
        for fragment in edit['edits']:
            old, new = fragment['old'], fragment['new']
            if not old or expected.count(old) != 1:
                raise ValueError('Proposed edit does not match one source fragment')
            expected = expected.replace(old, new, 1)
        extra = edit['test_source'].strip()
        if extra and all(path.read_text().strip() != extra for path in checks):
            path = self.output / f'{prefix}-check.py'
            compile(extra, str(path), 'exec')
            atomic_text(path, extra + '\n')
            checks.append(path)
        compile(expected, str(WORKER), 'exec')
        self.check_source()
        if source_path.read_text() == original and expected != original:
            atomic_text(source_path, expected)
        if source_path.read_text() != expected:
            raise RuntimeError('Candidate source does not match the reviewed edits')
        self.check_source()
        verification = self.job(f'{prefix}-verify', probe)
        regression = self.job(f'{prefix}-regression', baseline)
        extra_exits = [self.job(f'{prefix}-check-{index}', [probe[0], str(path)])
                       for index, path in enumerate(checks, 1)]
        if source_path.read_text() != expected:
            raise RuntimeError('Candidate changed during tests')
        try:
            findings = read(self.output / f'{prefix}-verify/stdout.log')
        except (OSError, ValueError):
            findings = {'error': 'Export check did not produce a report'}
        results = {'export': findings, 'export_exit': verification,
                   'regression_exit': regression, 'additional_exits': extra_exits}
        failed_jobs = [name for name, status in (
            (f'{prefix}-verify', verification), (f'{prefix}-regression', regression),
            *((f'{prefix}-check-{index}', status)
              for index, status in enumerate(extra_exits, 1)),
        ) if status]
        diagnostics = {name: (self.output / name / 'stderr.log').read_text()[-3000:]
                       for name in failed_jobs}
        verified = (findings == {'crossed_registers': [], 'idle_left_hand': []}
                    and verification == 0 and regression == 0 and not any(extra_exits))
        digest = hashlib.sha256(expected.encode()).hexdigest()
        review = self.model('review', f'{prefix}-review',
                            f'Independently review this pilot.\nBefore: {evidence}\n'
                            f'After: {results}\nFailure diagnostics: {diagnostics}\n'
                            f'Source diff:\n{self.git("diff", "--", str(WORKER))}\n'
                            f'Additional checks:\n{[path.read_text() for path in checks]}\n'
                            'Accept only if both staff cases pass and the change preserves '
                            'other parts and current exports. For a failure or demonstrated '
                            'coverage gap, revise and name the next correction and test. '
                            'Use blocked only for a specific prerequisite you can establish.', {
                                'decision': {'type': 'string',
                                             'enum': ['accept', 'revise', 'blocked']},
                                'summary': TEXT, 'objective': TEXT, 'next_test': TEXT,
                            })
        self.check_source()
        if source_path.read_text() != expected:
            raise RuntimeError('Source changed during review')
        atomic_text(self.output / f'{prefix}-candidate.py', expected)
        return {'candidate_sha256': digest, 'checks': [str(path) for path in checks],
                'results': results, 'diagnostics': diagnostics,
                'verified': verified, 'review': review}

    def run(self) -> None:
        if self.state.exists() and read(self.state)['phase'] in {'complete', 'blocked'}:
            return
        source_skill = (ROOT / '.agents/skills/music-source-finder/SKILL.md').resolve(strict=True)
        profile_file = (ROOT / 'docs/band-profile.md').resolve(strict=True)
        link = self.checkout / '.agents/skills/music-source-finder'
        if not link.is_symlink():
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(source_skill.parent, target_is_directory=True)
        if (link / 'SKILL.md').resolve(strict=True) != source_skill:
            raise RuntimeError('Source skill link changed in the checkout')
        profile = ['(version 1)', '(allow default)', '(deny network*)', '(deny file-write*)',
                   '(allow file-write* (literal "/dev/null"))']
        profile.append(f'(allow file-write* (subpath {json.dumps(str(self.scratch))}))')
        profile.append(f'(deny file-read* (subpath {json.dumps(str(Path.home()))}))')
        for path in (self.output, ROOT / '.venv', ROOT / 'environments/muscriptor',
                     Path.home() / '.local/share/uv/python'):
            profile.append(f'(allow file-read* (subpath {json.dumps(str(path.resolve()))}))')
        for path in (source_skill, profile_file):
            profile.append(f'(allow file-read* (literal {json.dumps(str(path))}))')
        atomic_text(self.output / 'offline.sb', '\n'.join(profile) + '\n')

        python = str(ROOT / '.venv/bin/python')
        baseline = [python, '-m', 'unittest', *BASELINE, '-q']
        probe = [python, 'scripts/check_keyboard_staff.py']
        if self.job('baseline', baseline) or self.job('tabcnn', [
            str(ROOT / 'environments/muscriptor/bin/python'), '-m', 'unittest',
            'test_tabcnn_transcription', '-q',
        ]):
            raise RuntimeError('Existing offline tests failed')
        reproduced = self.job('reproduce', probe)
        findings = read(self.output / 'reproduce/stdout.log')
        if findings.keys() != {'crossed_registers', 'idle_left_hand'} or reproduced != int(
            any(findings.values())
        ):
            raise RuntimeError('Export reproduction exit does not match its report')
        evidence = {'export': findings, 'export_exit': reproduced, 'regression_exit': 0,
                    'additional_exits': []}
        direction = {'objective': 'Enforce the two-staff keyboard MusicXML contract',
                     'next_test': 'Check crossed registers and an idle left hand'}
        previous = self.git('show', f'{self.source}:{WORKER}')
        checks: list[Path] = []
        seen: set[str] = set()
        for number in count(1):
            prefix = f'cycle-{number:04d}'
            receipt = self.output / f'{prefix}-result.json'
            if receipt.exists():
                result = read(receipt)
            else:
                result = self.cycle(prefix, previous, evidence, direction, baseline, probe, checks)
                save(receipt, result)
            direction = result['review']
            decision = direction['decision']
            if decision == 'accept' and result['verified']:
                candidate = (self.checkout / WORKER).read_bytes()
                if hashlib.sha256(candidate).hexdigest() != result['candidate_sha256']:
                    raise RuntimeError('Final candidate changed after verification')
                self.phase('complete', cycle=number, **result)
                return
            if decision == 'blocked':
                self.phase('blocked', cycle=number, reason=direction['summary'], **result)
                return
            if decision != 'revise' or not direction['objective'] or not direction['next_test']:
                raise RuntimeError('Review did not provide an actionable next correction and test')
            observation = json.dumps(result['results'], sort_keys=True)
            if observation in seen:
                raise RuntimeError('Reviewed cycle repeated the same evidence')
            seen.add(observation)
            previous = (self.output / f'{prefix}-candidate.py').read_text()
            if hashlib.sha256(previous.encode()).hexdigest() != result['candidate_sha256']:
                raise RuntimeError('Candidate receipt no longer matches the saved source')
            checks = [Path(path) for path in result['checks']]
            evidence = {**result['results'], 'diagnostics': result['diagnostics']}


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--checkout', type=Path)
    parser.add_argument('--source')
    parser.add_argument('--codex', type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not all((args.output, args.checkout, args.source, args.codex)):
        parser.error('The output, checkout, source and Codex path are required')
    if args.checkout.resolve() != args.output.resolve() / 'checkout':
        parser.error('Use a dedicated checkout inside the run directory')
    with (args.output / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervisor = Supervisor(args.output, args.checkout, args.source, args.codex)
        try:
            supervisor.run()
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            supervisor.phase('blocked', reason=str(error))
            raise


if __name__ == '__main__':
    main()
