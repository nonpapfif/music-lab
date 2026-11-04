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


def next_checks(result: dict) -> tuple[list[Path], str]:
    checks = [Path(path) for path in result['checks']]
    direction = result['review']
    retired = direction.get('retire_check', '')
    if retired:
        failing = [path for path, status in zip(
            checks, result['results']['additional_exits'], strict=True,
        ) if status and path.name == retired]
        if len(failing) != 1 or not direction.get('retire_reason', '').strip():
            raise RuntimeError('Review must identify one conflicting failed generated check')
        checks.remove(failing[0])
    return checks, retired


def observation_key(result: dict) -> str:
    results = result['results']
    failures = [Path(path).name for path, status in zip(
        result['checks'], results['additional_exits'], strict=True,
    ) if status]
    return json.dumps({
        'export': results['export'], 'export_exit': results['export_exit'],
        'regression_exit': results['regression_exit'], 'failed_generated_checks': sorted(failures),
    }, sort_keys=True)


class Supervisor:
    worker_file = WORKER
    contract = CONTRACT
    review_target = 'Both keyboard staff cases and the existing suite must pass.'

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
        if status not in ('', f' M {self.worker_file}\0') or (
            self.checkout / self.worker_file
        ).is_symlink():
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
        if self.job(name, [*argv, '-'], self.contract + '\n' + prompt, offline=False):
            raise RuntimeError(f'{role} failed; see the recorded Codex job')
        result = read(reply)
        if result.keys() != properties.keys():
            raise ValueError(f'Invalid {role} response fields')
        return result

    def passed(self, findings: dict) -> bool:
        return findings == {'crossed_registers': [], 'idle_left_hand': []}

    def verify(self, name: str, probe: list[str]) -> int:
        return self.job(name, probe)

    def review(self, name: str, prompt: str) -> dict:
        return self.model('review', name, prompt + '\n' + self.review_target + '\n'
                          'For a failure or demonstrated coverage gap, revise and name the next '
                          'correction and test. If an additional generated check demonstrably '
                          'conflicts with the intended behavior, use retire_check for its file '
                          'name and cite the conflicting assertions in retire_reason. Supply a '
                          'replacement in next_test. Otherwise use empty retirement fields. '
                          'Keep the fixed acceptance checks. Use blocked for an established '
                          'prerequisite.', {
                              'decision': {'type': 'string',
                                           'enum': ['accept', 'revise', 'blocked']},
                              'summary': TEXT, 'objective': TEXT, 'next_test': TEXT,
                              'retire_check': TEXT, 'retire_reason': TEXT,
                          })

    def cycle(self, prefix: str, original: str, evidence: dict, direction: dict,
              baseline: list[str], probe: list[str], checks: list[Path]) -> dict:
        source_path = self.checkout / self.worker_file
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
        compile(expected, str(self.worker_file), 'exec')
        self.check_source()
        if source_path.read_text() == original and expected != original:
            atomic_text(source_path, expected)
        if source_path.read_text() != expected:
            raise RuntimeError('Candidate source does not match the reviewed edits')
        self.check_source()
        verification = self.verify(f'{prefix}-verify', probe)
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
        verified = (self.passed(findings) and verification == 0 and regression == 0
                    and not any(extra_exits))
        digest = hashlib.sha256(expected.encode()).hexdigest()
        generated = {path.name: {'source': path.read_text(), 'exit': status}
                     for path, status in zip(checks, extra_exits, strict=True)}
        review = self.review(f'{prefix}-review',
                             f'Independently review this pilot.\nBefore: {evidence}\n'
                             f'After: {results}\nFailure diagnostics: {diagnostics}\n'
                             f'Source diff:\n{self.git("diff", "--", str(self.worker_file))}\n'
                             f'Additional checks:\n{generated}')
        self.check_source()
        if source_path.read_text() != expected:
            raise RuntimeError('Source changed during review')
        atomic_text(self.output / f'{prefix}-candidate.py', expected)
        return {'candidate_sha256': digest, 'checks': [str(path) for path in checks],
                'results': results, 'diagnostics': diagnostics,
                'verified': verified, 'review': review}

    def prepare_sandbox(self) -> None:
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

    def existing_tests(self) -> list[str]:
        python = str(ROOT / '.venv/bin/python')
        baseline = [python, '-m', 'unittest', *BASELINE, '-q']
        if self.job('baseline', baseline) or self.job('tabcnn', [
            str(ROOT / 'environments/muscriptor/bin/python'), '-m', 'unittest',
            'test_tabcnn_transcription', '-q',
        ]):
            raise RuntimeError('Existing offline tests failed')
        return baseline

    def run(self) -> None:
        if self.state.exists() and read(self.state)['phase'] in {'complete', 'blocked'}:
            return
        self.prepare_sandbox()
        baseline = self.existing_tests()
        probe = [baseline[0], 'scripts/check_keyboard_staff.py']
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
        self.run_cycles(evidence, direction, baseline, probe)

    def run_cycles(self, evidence: dict, direction: dict, baseline: list[str],
                   probe: list[str]) -> None:
        previous = self.git('show', f'{self.source}:{self.worker_file}')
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
                candidate = (self.checkout / self.worker_file).read_bytes()
                if hashlib.sha256(candidate).hexdigest() != result['candidate_sha256']:
                    raise RuntimeError('Final candidate changed after verification')
                self.phase('complete', cycle=number, **result)
                return
            if decision == 'blocked':
                self.phase('blocked', cycle=number, reason=direction['summary'], **result)
                return
            if decision != 'revise' or not direction['objective'] or not direction['next_test']:
                raise RuntimeError('Review did not provide an actionable next correction and test')
            checks, retired = next_checks(result)
            observation = observation_key(result)
            if observation in seen and not retired:
                raise RuntimeError('Reviewed cycle repeated the same evidence')
            seen.add(observation)
            previous = (self.output / f'{prefix}-candidate.py').read_text()
            if hashlib.sha256(previous.encode()).hexdigest() != result['candidate_sha256']:
                raise RuntimeError('Candidate receipt no longer matches the saved source')
            evidence = {**result['results'], 'diagnostics': result['diagnostics']}


class RealScoreSupervisor(Supervisor):
    worker_file = Path('scripts/score_pilot_candidate.py')
    contract = '''
You are one role in an offline guitar and keyboard transcription verification loop.
Python supplies evidence and executes tests. Return the requested JSON from the prompt.
Only scripts/score_pilot_candidate.py can change. Its three arguments are part, primary
note candidates, and optional alternative note candidates. Keep its callable interface.
Use only those inputs and generic signal or note rules. Do not encode song- or window-
specific pitches and times, access benchmark references, or change the acceptance gate.
Calibration exposes a small mismatch sample; holdout exposes only aggregate results.
Protect a passing keyboard result while addressing the guitar failures. Passing this
pilot establishes agreement with independent estimators on these clips. Report musical
accuracy, playable arrangements, and rehearsal separately. Use English.
'''
    review_target = ('Accept only when the frozen comparison passes both parts in both '
                     'windows, all regressions pass, and the correction uses no benchmark leakage.')

    def passed(self, findings: dict) -> bool:
        return findings.get('passed') is True

    def verify(self, name: str, probe: list[str]) -> int:
        manifest_names = ('recording.json', 'alternate-evidence.json')
        identity_file = self.output / 'input-identity.json'
        manifest_hashes = {name: hashlib.sha256((self.output / name).read_bytes()).hexdigest()
                           for name in manifest_names}
        if identity_file.exists():
            if read(identity_file) != manifest_hashes:
                raise RuntimeError('Frozen input manifests changed')
        else:
            save(identity_file, manifest_hashes)
        frozen = read(self.output / 'recording.json')['frozen_inputs_sha256']
        frozen = {**frozen, **read(self.output / 'alternate-evidence.json')}
        for name_of_input, expected in frozen.items():
            path = (self.output / name_of_input).resolve(strict=True)
            if not path.is_relative_to(self.output / 'inputs'):
                raise RuntimeError('Frozen input left the run directory')
            with path.open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if actual != expected:
                raise RuntimeError(f'Frozen evidence changed: {name_of_input}')
        return self.job(name, [*probe, '--output', str(self.scratch / name)])

    def run(self) -> None:
        if self.state.exists() and read(self.state)['phase'] in {'complete', 'blocked'}:
            return
        self.prepare_sandbox()
        baseline = self.existing_tests()
        probe = [baseline[0], 'scripts/check_real_score.py', '--run', str(self.output)]
        exit_code = self.verify('reproduce', probe)
        findings = read(self.output / 'reproduce/stdout.log')
        if exit_code != int(not self.passed(findings)):
            raise RuntimeError('The real score comparison exit differs from its report')
        evidence = {'export': findings, 'export_exit': exit_code, 'regression_exit': 0,
                    'additional_exits': []}
        direction = self.review('baseline-review',
                                f'Baseline on real audio:\n{evidence}\n'
                                'Choose the next repair and a test from this result. '
                                'An alternate guitar estimator is available to the candidate. '
                                'Use the unchanged event pool recall to distinguish a filtering '
                                'problem from a lack of candidate evidence.')
        if direction['decision'] == 'blocked':
            self.phase('blocked', reason=direction['summary'], review=direction)
        elif direction['decision'] == 'accept' and self.passed(findings):
            self.phase('complete', cycle=0, results=evidence, verified=True, review=direction,
                       candidate_sha256=hashlib.sha256(
                           (self.checkout / self.worker_file).read_bytes(),
                       ).hexdigest())
        elif direction['decision'] == 'revise' and direction['objective'] and direction['next_test']:
            self.run_cycles(evidence, direction, baseline, probe)
        else:
            raise RuntimeError('Baseline review did not supply an actionable correction and test')


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--checkout', type=Path)
    parser.add_argument('--source')
    parser.add_argument('--codex', type=Path)
    parser.add_argument('--score-volume', type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not all((args.output, args.checkout, args.source, args.codex)):
        parser.error('The output, checkout, source and Codex path are required')
    if args.checkout.resolve() != args.output.resolve() / 'checkout':
        parser.error('Use a dedicated checkout inside the run directory')
    if args.score_volume:
        volume = args.score_volume.resolve(strict=True)
        if not volume.is_mount() or not args.output.resolve().is_relative_to(volume):
            parser.error('Use a run on the mounted external volume')
    with (args.output / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervisor_type = RealScoreSupervisor if args.score_volume else Supervisor
        supervisor = supervisor_type(args.output, args.checkout, args.source, args.codex)
        try:
            supervisor.run()
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            supervisor.phase('blocked', reason=str(error))
            raise


if __name__ == '__main__':
    main()
