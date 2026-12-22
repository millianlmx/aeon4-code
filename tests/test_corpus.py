import io
import json
import tempfile
import unittest
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from draft.corpus import MAX_COUNT, main, prompts


class CorpusTests(unittest.TestCase):
    def test_seed_and_kind_balance(self):
        rows = list(prompts(200, 17))
        self.assertEqual(rows, list(prompts(200, 17)))
        self.assertNotEqual(rows, list(prompts(200, 18)))
        self.assertEqual(Counter(row['kind'] for row in rows),
                         {'agent': 70, 'code': 50, 'edit': 40, 'debug': 20, 'long': 20})
        self.assertEqual({row['kind'] for row in prompts(5, 17)},
                         {'agent', 'code', 'edit', 'debug', 'long'})

    def test_pilot_covers_each_domain_with_independent_code_and_tool_groups(self):
        kinds = defaultdict(Counter)
        groups = defaultdict(set)
        for row in prompts(200, 42):
            domain, kind = row['domain'], row['kind']
            kinds[domain][kind] += 1
            groups[domain, kind].add(row['group'])
        self.assertEqual(set(kinds), {'general', 'postgres_migration', 'postgres_concurrency',
                                      'go_protocol', 'go_reader', 'project'})
        for domain, counts in kinds.items():
            scale = 5 if domain == 'general' else 1
            self.assertEqual(counts, {'agent': 7 * scale, 'code': 5 * scale, 'edit': 4 * scale,
                                      'debug': 2 * scale, 'long': 2 * scale})
            # Losing every tool turn must still leave a full set of groups.
            self.assertEqual(len(groups[domain, 'code']), 5 * scale)
            self.assertEqual(groups[domain, 'agent'], groups[domain, 'code'])

    def test_full_capacity_no_duplicate_inputs_or_cross_group_families(self):
        seen = set()
        by_group = defaultdict(set)
        domains = {}
        for row in prompts(MAX_COUNT, 0):
            messages = row['messages']
            seen.add(sha256(json.dumps(messages).encode()).digest())
            self.assertEqual(domains.setdefault(row['group'], row['domain']), row['domain'])
            by_group[row['group']].add(row['kind'])
        self.assertEqual(len(seen), MAX_COUNT)
        self.assertGreater(len(by_group), 1)
        for kinds in by_group.values():
            self.assertEqual(kinds, {'agent', 'code', 'edit', 'debug', 'long'})

    def test_agent_history_is_paired_and_matches_tool_schemas(self):
        stages = set()
        calls = set()
        for row in prompts(200, 5):
            messages = row['messages']
            self.assertEqual(messages[0]['role'], 'user')
            if row['kind'] != 'agent':
                self.assertNotIn('tools', row)
                self.assertEqual(len(messages), 1)
                continue
            schemas = {tool['function']['name']: tool['function']['parameters'] for tool in row['tools']}
            stages.add(messages[-1]['role'])
            self.assertEqual(len(messages) % 2, 1)
            ids = set()
            for assistant, result in zip(messages[1::2], messages[2::2]):
                self.assertEqual(assistant['role'], 'assistant')
                self.assertFalse(assistant['content'])
                call, = assistant['tool_calls']
                self.assertNotIn(call['id'], ids)
                ids.add(call['id'])
                self.assertEqual(call['type'], 'function')
                function = call['function']
                calls.add(function['name'])
                schema = schemas[function['name']]
                args = function['arguments']
                self.assertIsInstance(args, dict)
                self.assertLessEqual(set(schema['required']), args.keys())
                self.assertLessEqual(args.keys(), schema['properties'].keys())
                self.assertEqual(result['role'], 'tool')
                self.assertEqual(result['tool_call_id'], call['id'])
                self.assertTrue(result['content'])
        self.assertEqual(stages, {'user', 'tool'})
        self.assertEqual(calls, {'read_file', 'search_code', 'run_tests'})

    def test_generation_is_independent_of_workspace_and_environment(self):
        baseline = list(prompts(40, 31))
        with (patch.dict('os.environ', {'HOME': '/private/fixture', 'USER': 'private-marker'}),
              patch('builtins.open', side_effect=AssertionError('unexpected file access')),
              patch('io.open', side_effect=AssertionError('unexpected file access')),
              patch('os.scandir', side_effect=AssertionError('unexpected directory scan')),
              patch('subprocess.Popen', side_effect=AssertionError('unexpected tool execution'))):
            self.assertEqual(list(prompts(40, 31)), baseline)

    def test_cli_writes_jsonl_and_rejects_bad_limits_before_opening_output(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            path = Path(root) / 'data' / 'prompts.jsonl'
            for count in (0, -1, MAX_COUNT + 1):
                with self.assertRaises(SystemExit) as error:
                    main([str(path), '--count', str(count)])
                self.assertEqual(error.exception.code, 2)
                self.assertFalse(path.exists())
            main([str(path), '--count', '23', '--seed', '19'])
            with self.assertRaises(SystemExit):
                main([str(path), '--count', '1'])
            rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            self.assertEqual(rows, list(prompts(23, 19)))
