import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from draft.capture import _continue, _index, _prompts, _resume, _stamp, _target_id


class CaptureTests(unittest.TestCase):
    def test_alignment_and_both_qwen_stop_tokens(self):
        stops = {248044, 248046}
        prompt = [248046, 7, 42]
        for eos in stops:
            with self.subTest(eos=eos):
                context = np.full((24, 2), -1, dtype=np.float16)

                def step(token, position):
                    # A counting target emits EOS after seven generated inputs.
                    winner = eos if token == 16 else token + 1
                    ids = np.arange(100, 132)
                    ids[5] = winner
                    scores = -np.abs(np.arange(32) - 5) + token
                    return winner, (token, position), ids, scores

                result = _continue(prompt, 10, stops, context, step)
                expected = prompt + list(range(10, 17)) + [eos]
                np.testing.assert_array_equal(result['ids'], expected)
                np.testing.assert_array_equal(result['context'][:3], -1)
                np.testing.assert_array_equal(result['context'][3:, 0], expected[3:-1])
                np.testing.assert_array_equal(result['context'][3:, 1], range(3, len(expected) - 1))
                np.testing.assert_array_equal(result['teacher_ids'][:, 0], expected[4:])
                np.testing.assert_array_equal(result['teacher_logits'][:, 0], expected[3:-1])
                self.assertEqual(result['teacher_ids'].shape, (7, 32))
                for name in ('ids', 'teacher_ids'):
                    self.assertEqual(result[name].dtype, np.int32)
                self.assertEqual(result['context'].dtype, np.float16)
                self.assertEqual(result['teacher_logits'].dtype, np.float32)

    def test_retained_teacher_scores_keep_close_distinct_logits(self):
        def step(token, position):
            scores = np.full(32, -1, dtype=np.float32)
            scores[:2] = [16.0005, 16.001]
            return 1, (token,), np.arange(32), scores

        result = _continue([0], 1, {99}, np.zeros((8, 1), dtype=np.float16), step)
        np.testing.assert_array_equal(result['teacher_ids'][0, :2], [1, 0])
        self.assertGreater(result['teacher_logits'][0, 0], result['teacher_logits'][0, 1])

    def test_length_cap_and_tied_argmax_outside_partition(self):
        def step(token, position):
            return token + 1, (token,), np.arange(32, 64), np.full(32, 4.)

        context = np.zeros((8, 1), dtype=np.float16)
        result = _continue([0], 1, {99}, context, step)
        np.testing.assert_array_equal(result['ids'], range(9))
        np.testing.assert_array_equal(result['teacher_ids'][:, 0], range(2, 9))
        np.testing.assert_array_equal(result['teacher_logits'], 4.)
        self.assertIsNone(_continue([0], 1, {1}, context, step))
        self.assertIsNone(_continue([0], 1, {7}, context, step))

    def test_group_split_ignores_skips_and_input_order(self):
        def split(groups):
            rows = [dict(kind='edit', group=g) for g in groups]
            samples = {str(i): None if g == 'skip' else dict(prompt=3) for i, g in enumerate(groups)}
            records = _index(rows, samples)
            for record in records:
                self.assertNotIn('domain', record)
            return {(r['group'], r['split']) for r in records}

        groups = ['a', 'skip', 'b', 'a', 'b']
        result = split(groups)
        self.assertEqual(result, split(groups[::-1]))
        self.assertEqual(len(result), 2)
        self.assertEqual({s for _, s in result}, {'train', 'held'})
        self.assertEqual(split(['a', 'skip', 'a']), {('a', 'train')})

    def test_pilot_split_replaces_skipped_holdouts_in_each_domain(self):
        from draft.corpus import prompts

        rows = list(prompts(200, 42))
        domains = {row['group']: row['domain'] for row in rows}
        samples = {str(i): dict(prompt=3) for i in range(len(rows))}
        held = {r['group'] for r in _index(rows, samples) if r['split'] == 'held'}
        self.assertEqual({domains[g] for g in held}, set(domains.values()))
        # Drop the entire original holdout plus every tool and long prompt.
        for i, row in enumerate(rows):
            if row['group'] in held or row['kind'] in ('agent', 'long'):
                samples[str(i)] = None
        splits = {}
        for record in _index(rows, samples):
            group = record['group']
            self.assertNotIn(group, held)
            self.assertEqual(record['domain'], domains[group])
            self.assertEqual(splits.setdefault(group, record['split']), record['split'])
        for domain in set(domains.values()):
            self.assertEqual({s for g, s in splits.items() if domains[g] == domain}, {'train', 'held'})

    def test_split_keeps_custom_groups_intact_with_mixed_or_unique_tags(self):
        def split(tags):
            rows = [dict(kind='edit', group=g, domain=d) for g, d in tags]
            records = _index(rows, {str(i): dict(prompt=3) for i in range(len(rows))})
            assignments = {}
            for r in records:
                self.assertEqual(assignments.setdefault(r['group'], r['split']), r['split'])
            self.assertEqual(set(assignments.values()), {'train', 'held'})
            return assignments

        tagged = [('a', 'sql'), ('b', 'sql'), ('c', 'go'), ('d', 'go'),
                  ('shared', 'go'), ('shared', 'sql'), ('other', ['metadata'])]
        self.assertEqual(split(tagged), split(tagged[::-1]))
        self.assertEqual(split([('a', 'one'), ('b', 'two')]), split([('a', None), ('b', None)]))

    def test_resume_rejects_changed_inputs_and_replaced_archives(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            target = root / 'target'
            target.mkdir()
            (target / 'config.json').write_text('{}')
            shard = target / 'model.safetensors'
            shard.write_bytes(b'old')
            prompts = root / 'prompts.jsonl'
            row = dict(kind='edit', group='a', messages=[dict(role='user', content='x')])
            prompts.write_text(json.dumps(row) + '\n')
            output = root / 'features'
            output.mkdir()

            def identity():
                return dict(target_id=_target_id(target), prompts_sha256=_prompts(prompts, None)[1])

            state = _resume(output, identity())
            path = output / '000000.npz'
            np.savez(path, ids=np.arange(4))
            state['samples']['0'] = dict(prompt=1, stamp=_stamp(path))
            (output / 'manifest.json').write_text(json.dumps(state))
            self.assertEqual(_resume(output, identity())['samples'], state['samples'])
            path.write_bytes(b'interrupted')
            self.assertEqual(_resume(output, identity())['samples'], {})
            original = prompts.read_text()
            prompts.write_text(original.replace('"x"', '"y"'))
            with self.assertRaisesRegex(ValueError, 'inputs'):
                _resume(output, identity())
            prompts.write_text(original)
            shard.write_bytes(b'new weights')
            with self.assertRaisesRegex(ValueError, 'inputs'):
                _resume(output, identity())


if __name__ == '__main__':
    unittest.main()
