from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import music_copy as app


def arrangement(**changes):
    data = {'status': 'partial', 'summary': 'Draft', 'evidence': [], 'issues': [],
            'part': 'guitar', 'bpm': 102, 'meter': '4/4', 'changes': [], 'patch_notes': [],
            'events': [{'start_beat': 0, 'duration_beats': 1, 'pitches': [40, 47],
                        'hand': 'single', 'strings': [6, 5], 'frets': [0, 2]}]}
    data.update(changes)
    return app.Arrangement.model_validate(data)


class PipelineTests(unittest.TestCase):
    def test_playable_guitar(self):
        self.assertEqual(app.score_errors(arrangement()), [])

    def test_fret_limit(self):
        score = arrangement()
        score.events[0].frets = [22, 2]
        self.assertTrue(any('21 frets' in x for x in app.score_errors(score)))

    def test_span_three_is_rejected(self):
        score = arrangement()
        score.events[0].frets = [1, 4]
        self.assertTrue(any('span' in x for x in app.score_errors(score)))

    def test_same_string_collision(self):
        score = arrangement()
        score.events[0].strings = [6, 6]
        self.assertTrue(any('same string' in x for x in app.score_errors(score)))

    def test_tab_pitch_mismatch(self):
        score = arrangement()
        score.events[0].pitches = [41, 47]
        self.assertTrue(any('mismatch' in x for x in app.score_errors(score)))

    def test_bass_range(self):
        score = arrangement(part='bass')
        score.events[0].pitches = [23]
        score.events[0].strings = [4]
        score.events[0].frets = [0]
        self.assertTrue(any('E1' in x for x in app.score_errors(score)))

    def test_keyboard_hand_span(self):
        score = arrangement(part='keyboard')
        score.events[0].hand = 'right'
        score.events[0].pitches = [60, 76]
        self.assertTrue(any('span' in x for x in app.score_errors(score)))

    def test_overlapping_hand(self):
        score = arrangement(part='keyboard')
        score.events[0].hand = 'right'
        score.events.append(score.events[0].model_copy())
        self.assertTrue(any('Overlapping' in x for x in app.score_errors(score)))

    def test_score_flags_notes_below_standard_tuning_without_claiming_original_tuning(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            app.write_json(run / 'separation.json', {})
            app.write_json(run / 'extra-stems.json', {'guitar': 'guitar.wav', 'bass': 'bass.wav'})
            evidence = [{'claim': 'The rhythm guitar uses Drop D', 'basis': 'source',
                         'url': None, 'time_seconds': None}]
            app.write_json(run / 'analysis.json', {'evidence': evidence})
            for part, pitch in (('guitar', 38), ('bass', 28)):
                folder = run / 'scores' / part
                folder.mkdir(parents=True)
                app.write_json(folder / 'candidates.json', {
                    'notes': [{'pitch': pitch, 'start_seconds': 5}],
                })
            with patch.object(app, 'command'), \
                 patch.object(app, 'inspect_audio', return_value={'duration_seconds': 10}), \
                 patch.object(app, 'call_model', return_value=arrangement()) as model:
                result = app.score_stage(run, {})
            self.assertEqual([issue['part'] for issue in result['issues']], ['guitar'])
            notice = result['issues'][0]['message']
            self.assertIn('5.00 s', notice)
            self.assertIn('MIDI 38', notice)
            self.assertIn('does not establish the original tuning', notice)
            payload = model.call_args_list[0].args[2]
            self.assertIn('Prefer standard tuning', payload['instruction'])
            self.assertEqual(payload['source_evidence'], evidence)
            self.assertEqual(app.read_json(run / 'review.json')['issues'], result['issues'])

    def test_output_cost_includes_all_generated_tokens(self):
        usage = {'input_tokens': 10_000, 'output_tokens': 2_000,
                 'output_tokens_details': {'reasoning_tokens': 1_500}}
        self.assertAlmostEqual(app.spend(usage, 'gpt-6.1-sol', app.config()), 0.04)

    def test_long_input_cost(self):
        usage = {'input_tokens': 300_000, 'output_tokens': 2_000}
        self.assertAlmostEqual(app.spend(usage, 'gpt-6.1-sol', app.config()), 1.23)

    def test_search_cost(self):
        self.assertAlmostEqual(app.spend({}, 'gpt-6-luna', app.config(), 3), 0.03)

    def test_failed_stage_does_not_block_independent_effects(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            app.write_json(run / 'request.json', {'song': 'Test', 'budget_usd': 0,
                                                 'stages': list(app.STAGES)})
            app.write_json(run / 'workflow.json', {'stages': {
                'orchestrator': {'status': 'completed'}}})
            with patch.object(app, 'source_stage', return_value={'status': 'completed'}), \
                 patch.object(app, 'analysis_stage', return_value={'status': 'partial'}), \
                 patch.object(app, 'separation_stage', return_value={'status': 'partial'}), \
                 patch.object(app, 'score_stage', side_effect=RuntimeError('Score failed')), \
                 patch.object(app, 'effects_stage', return_value={'status': 'partial'}) as effects:
                result = app.execute(run)
            effects.assert_called_once()
            self.assertEqual(result['stages']['score']['status'], 'failed')
            self.assertEqual(result['status'], 'partial')
            self.assertTrue((run / 'delivery.zip').is_file())

    def test_default_run_does_not_start_scores_or_effects(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            app.write_json(run / 'request.json', {'song': 'Test', 'budget_usd': 0})
            app.write_json(run / 'workflow.json', {'stages': {
                'orchestrator': {'status': 'completed'}}})
            with patch.object(app, 'source_stage', return_value={'status': 'completed'}), \
                 patch.object(app, 'analysis_stage', return_value={'status': 'completed'}), \
                 patch.object(app, 'separation_stage', return_value={'status': 'partial'}), \
                 patch.object(app, 'score_stage') as score, \
                 patch.object(app, 'effects_stage') as effects:
                result = app.execute(run)
            score.assert_not_called()
            effects.assert_not_called()
            self.assertEqual(result['stages']['score']['status'], 'skipped')
            self.assertEqual(result['stages']['effects']['status'], 'skipped')

    def test_completed_stages_are_not_repeated(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            app.write_json(run / 'request.json', {'song': 'Test', 'budget_usd': 0})
            app.write_json(run / 'workflow.json', {'stages': {
                stage: {'status': 'completed'} for stage in (*app.STAGES, 'orchestrator')}})
            with patch.object(app, 'source_stage') as source:
                app.execute(run)
            source.assert_not_called()

    def test_unknown_api_submission_is_not_repeated(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            payload = {'song': 'Test'}
            signature = app.hashlib.sha256(('source' + json.dumps(
                payload, ensure_ascii=False)).encode()).hexdigest()
            app.write_json(run / 'usage.json', {'calls': [
                {'signature': signature, 'status': 'uncertain'}]})
            with patch('openai.OpenAI') as client:
                with self.assertRaisesRegex(app.Blocked, 'Uncertain'):
                    app.call_model(run, 'source', payload, app.Source)
            client.assert_not_called()

    def test_validation_escalates_luna_to_sol(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            app.write_json(run / 'request.json', {'budget_usd': 5})
            report = {'status': 'partial', 'summary': 'Plan', 'evidence': [], 'issues': [],
                      'parts': ['guitar'], 'review_priorities': []}
            response = SimpleNamespace(status='completed', output=[], usage=None, id='mock',
                                       output_text=json.dumps(report),
                                       model_dump=lambda **kwargs: {'mock': True})
            with patch('openai.OpenAI') as client, patch.object(app, 'api_key', return_value='test'):
                client.return_value.responses.create.return_value = response
                checker = unittest.mock.Mock(side_effect=[['Conflict'], []])
                app.call_model(run, 'source', {'song': 'Test'}, app.Plan, validator=checker)
                calls = client.return_value.responses.create.call_args_list
                self.assertEqual([c.kwargs['model'] for c in calls],
                                 ['gpt-6-luna', 'gpt-6.1-sol'])

    def test_budget_blocks_before_api_request(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            app.write_json(run / 'request.json', {'budget_usd': 0})
            with patch('openai.OpenAI') as client, patch.object(app, 'api_key', return_value='test'):
                with self.assertRaisesRegex(app.Blocked, 'budget'):
                    app.call_model(run, 'source', {'song': 'Test'}, app.Plan)
                client.return_value.responses.create.assert_not_called()


if __name__ == '__main__':
    unittest.main()
