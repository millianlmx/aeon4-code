"""Write synthetic coding prompts without reading a workspace or running tools."""

import argparse
import json
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from random import Random
from textwrap import indent


@dataclass(frozen=True)
class Task:
    name: str
    params: str
    contract: str
    example: Callable[[int], tuple[list, object]]  # positional arguments, expected value
    python: str
    javascript: str


# Each pair of implementations has the same regression. Keep every translation,
# fixture and workflow stage in one split by using the task name as the group.
TASKS = (
    Task('next_slot', 'now, period',
         'Return the earliest multiple of period at or after now. Times are nonnegative integer ticks.',
         lambda n: ([n * (n + 1), n], n * (n + 1)),
         'return (now // period + 1) * period',
         'return (Math.floor(now / period) + 1) * period;'),
    Task('clip_label', 'label, width',
         'Leave short ASCII labels alone. If a label is too long, fit it into width characters including a final … . Width is positive.',
         lambda n: (['build-artifact.zip', n], 'build-artifact.zip'[:n - 1] + '…'),
         'if len(label) <= width:\n    return label\nreturn label[:width] + "…"',
         'if (label.length <= width) return label;\nreturn label.slice(0, width) + "…";'),
    Task('mean_wait', 'samples',
         'Average the recorded waits in milliseconds. Skip nulls but count zero. Return null if no samples remain.',
         lambda n: ([[None, 0, 2 * n, None]], n),
         'valid = [s for s in samples if s]\nreturn sum(valid) / len(valid) if valid else None',
         'const valid = samples.filter(Boolean);\nreturn valid.length ? valid.reduce((a, b) => a + b) / valid.length : null;'),
    Task('overlay', 'defaults, overrides',
         'Merge two flat maps into a new map. An explicit null in overrides deletes that key; zero is a valid override.',
         lambda n: ([{'limit': n, 'ttl': n}, {'ttl': None, 'limit': 0}], {'limit': 0}),
         'out = defaults.copy()\nfor key, value in overrides.items():\n    if value:\n        out[key] = value\nreturn out',
         'const out = {...defaults};\nfor (const [key, value] of Object.entries(overrides)) {\n  if (value) out[key] = value;\n}\nreturn out;'),
    Task('latest_reading', 'samples',
         'Return the value with the greatest timestamp from a nonempty, unordered list of [timestamp, value] pairs. Timestamps are unique.',
         lambda n: ([[[n, 9], [n + 3, 5], [n + 1, 7]]], 5),
         'return samples[-1][1]',
         'return samples[samples.length - 1][1];'),
    Task('retry_delay', 'base, attempt, cap',
         'The first retry waits base seconds. Double the wait on each subsequent retry, never exceeding cap. Attempt numbers start at one.',
         lambda n: ([3, n, 3 * 2 ** (n - 1) + 1], 3 * 2 ** (n - 1)),
         'return min(cap, base * 2 ** attempt)',
         'return Math.min(cap, base * 2 ** attempt);'),
    Task('in_window', 'ticks, start, stop',
         'Keep the timestamps from start inclusive to stop exclusive, in arrival order. Duplicates are significant.',
         lambda n: ([[n + 2, n, n - 1, n, n + 1], n, n + 2], [n, n, n + 1]),
         'return [t for t in ticks if start <= t <= stop]',
         'return ticks.filter(t => t >= start && t <= stop);'),
    Task('first_match', 'keys, target',
         'Return the zero-based index of the first matching string, or null when absent.',
         lambda n: ([[f'k{n}', 'other', f'k{n}'], f'k{n}'], 0),
         'for i, key in enumerate(keys):\n    if key == target and i:\n        return i\nreturn None',
         'return keys.findIndex(key => key === target) || null;'),
    Task('tax_cents', 'prices, percent',
         'Compute a whole-cent tax on a list of nonnegative cent amounts. Apply the integer percentage to the subtotal and round down once.',
         lambda n: ([[10 * n + 5, 5], 10], n + 1),
         'return sum(p * percent // 100 for p in prices)',
         'return prices.reduce((sum, p) => sum + Math.floor(p * percent / 100), 0);'),
    Task('strip_mount', 'path, mount',
         'Remove the mount prefix once, only at a path segment boundary. Keep a leading slash and map an exact match to /. Mount has no trailing slash.',
         lambda n: ([f'/v{n}/docs/v{n}/index', f'/v{n}'], f'/docs/v{n}/index'),
         'return path.replace(mount, "") or "/"',
         'return path.replaceAll(mount, "") || "/";'),
    Task('changes_only', 'states',
         'Collapse each consecutive run of equal state codes to one code. Preserve transitions back to an earlier state.',
         lambda n: ([[n, n, 0, 0, n]], [n, 0, n]),
         'return list(dict.fromkeys(states))',
         'return [...new Set(states)];'),
    Task('dispatch_order', 'jobs',
         'Return job IDs by descending priority. Preserve submission order for ties. Each input pair is [priority, id].',
         lambda n: ([[[n, 4], [n + 1, 8], [n, 7]]], [8, 4, 7]),
         'return [job[1] for job in sorted(jobs, reverse=True)]',
         'const sorted = [...jobs].sort((a, b) => b[0] - a[0] || b[1] - a[1]);\nreturn sorted.map(job => job[1]);'),
    Task('available_units', 'initial, movements',
         'Apply signed stock movements in order. Clamp the balance to zero after each movement; never carry debt into a restock.',
         lambda n: ([n, [-n - 2, n, -1]], n - 1),
         'return max(0, initial + sum(movements))',
         'return Math.max(0, movements.reduce((a, b) => a + b, initial));'),
    Task('csv_field', 'value',
         'Encode one string as a CSV field. Quote it only if it contains a comma, a double quote, CR or LF. Double embedded quotes.',
         lambda n: ([f'rack "{n}", west'], f'"rack ""{n}"", west"'),
         '''if ',' in value:
    return '"' + value + '"'
return value''',
         '''return value.includes(',') ? '"' + value + '"' : value;'''),
    Task('group_files', 'entries',
         'Collect filenames by directory from [directory, filename] pairs, preserving arrival order within each directory.',
         lambda n: ([[['src', f't{n}.h'], ['lib', 'x.c'], ['src', 'main.c']]],
                    {'src': [f't{n}.h', 'main.c'], 'lib': ['x.c']}),
         'out = {}\nfor directory, name in entries:\n    out[directory] = [name]\nreturn out',
         'const out = {};\nfor (const [dir, name] of entries) out[dir] = [name];\nreturn out;'),
    Task('shares', 'total, workers',
         'Split a nonnegative integer total evenly across a positive worker count. Give the first workers one extra unit each until the remainder is spent.',
         lambda n: ([n * 3 + 2, 3], [n + 1, n + 1, n]),
         'return [total // workers] * workers',
         'return Array(workers).fill(Math.floor(total / workers));'),
    Task('parse_setting', 'line',
         'Split a setting at the first equals sign. Trim the key but preserve the entire value. Return null for no separator or an empty key.',
         lambda n: ([f' mode = level={n}='], ['mode', f' level={n}=']),
         'parts = line.split("=")\nif len(parts) != 2:\n    return None\nreturn [parts[0].strip(), parts[1]]',
         'const parts = line.split("=");\nif (parts.length !== 2) return null;\nreturn [parts[0].trim(), parts[1]];'),
    Task('batch_items', 'items, size',
         'Partition items into consecutive batches of positive size. Keep a short final batch. Empty input yields no batches.',
         lambda n: ([list(range(n + 1)), n], [list(range(n)), [n]]),
         'return [items[i:i + size] for i in range(0, len(items) - size + 1, size)]',
         'const out = [];\nfor (let i = 0; i + size <= items.length; i += size) {\n  out.push(items.slice(i, i + size));\n}\nreturn out;'),
    Task('suffix_bytes', 'packet, count',
         'Return up to count bytes from the end of a byte array in original order. Count is nonnegative. Return an empty array for zero.',
         lambda n: ([[n, 0, 255], 0], []),
         'return packet[-count:]',
         'return packet.slice(-count);'),
    Task('format_duration', 'seconds',
         'Format nonnegative whole seconds as minutes:seconds. Pad seconds to two digits and allow minutes above 59.',
         lambda n: ([3600 + 60 * n + 3], f'{60 + n}:03'),
         'minutes = seconds // 60 % 60\nreturn f"{minutes}:{seconds % 60:02d}"',
         'const minutes = Math.floor(seconds / 60) % 60;\nreturn `${minutes}:${String(seconds % 60).padStart(2, "0")}`;'),
    Task('rolling_sum', 'values, width',
         'Return the sum of each complete sliding window of positive width, including the last one. Use linear time.',
         lambda n: ([[n, -1, 4, n], 3], [n + 3, n + 3]),
         'out = []\nfor i in range(len(values) - width):\n    out.append(sum(values[i:i + width]))\nreturn out',
         'const out = [];\nfor (let i = 0; i < values.length - width; i++) {\n  out.push(values.slice(i, i + width).reduce((a, b) => a + b));\n}\nreturn out;'),
    Task('pair_totals', 'left, right',
         'Add two lists of counters element by element. Treat missing positions in the shorter list as zero.',
         lambda n: ([[n, 1], [3, n, 4]], [n + 3, n + 1, 4]),
         'return [a + b for a, b in zip(left, right)]',
         'return left.map((v, i) => v + right[i]);'),
    Task('parse_version', 'version',
         'Parse a release tag into three decimal integers. Allow a single leading v and ignore a suffix beginning with a hyphen. Inputs are well formed.',
         lambda n: ([f'v{n}.12.0-rc.3'], [n, 12, 0]),
         'return [int(part) for part in version.removeprefix("v").split(".")]',
         'return version.replace(/^v/, "").split(".").map(Number);'),
    Task('sorted_ports', 'ports',
         'Sort a list of decimal port strings in ascending numeric order, keeping the original strings and duplicate entries.',
         lambda n: ([['100', str(n), '9', '9']], sorted(['100', str(n), '9', '9'], key=int)),
         'return sorted(ports)',
         'return [...ports].sort();'),
    Task('count_words', 'text',
         'Count words in an ASCII string, using runs of whitespace as separators. Ignore leading and trailing whitespace.',
         lambda n: (['  log\t' + 'item ' * n + '\n'], n + 1),
         'return len(text.split(" "))',
         'return text.split(" ").length;'),
)


@dataclass(frozen=True)
class Project:
    name: str
    contract: str
    source: str
    regression: str
    boundary: str


# Each project owns one failure, including its clean-room implementation,
# repair, tool history and extended integration cases.
PROJECTS = {
    'postgres_migration': (
        Project('kiln_clock',
                'PostgreSQL 16: firings(id bigint primary key, lit_at timestamptz not null, minutes int not null) '
                'is append-only. Introduce a non-null timestamptz due_at computed from each row, then allow '
                'explicit overrides. Old clients omit due_at. Keep inserts working during a resumable backfill.',
                '''-- kiln_clock
ALTER TABLE firings ADD COLUMN due_at timestamptz DEFAULT now();
UPDATE firings SET due_at = lit_at + minutes * interval '1 minute'
WHERE due_at IS NULL;
ALTER TABLE firings ALTER COLUMN due_at SET NOT NULL;''',
                'Migrate {n} historical firings lit at 12:00 UTC for 40 minutes each. All must be due at '
                '12:40 on that date, not at deployment time.',
                'An operator supplies a corrected deadline while a worker is between batches. A restart '
                'must preserve it. Show how to validate the invariant without a long exclusive scan.'),
        Project('depot_link',
                'PostgreSQL 16: depots(id bigint primary key, fleet int, code text, unique(fleet,code)) and '
                'loads(id bigint primary key, fleet int, depot_code text) have no nulls. Add loads.depot_id, '
                'backfill by fleet and code, and enforce fleet consistency with a composite foreign key. '
                'Report orphans for repair. Old writers keep using codes during rollout. Depot keys are stable.',
                '''-- depot_link
ALTER TABLE loads ADD COLUMN depot_id bigint REFERENCES depots(id);
UPDATE loads l SET depot_id = d.id FROM depots d WHERE l.depot_code = d.code;
ALTER TABLE loads ALTER COLUMN depot_id SET NOT NULL;''',
                '{n} fleets use code X, each with a distinct depot. Every load must link inside its fleet; '
                'a missing X in another fleet must remain unmatched.',
                'A load changes code after its original backfill batch commits. Include the transition '
                'for old writers and the point when it is safe to remove that compatibility step.'),
        Project('stencil_names',
                'PostgreSQL 16: stencils(id bigint primary key, studio int not null, label text not null) '
                'and prints(id bigint primary key, stencil_id bigint references stencils) are live. '
                'Make lower(btrim(label)) unique within a studio, keeping the lowest id and redirecting '
                'all references. No other tables reference stencils. Avoid blocking writes for the index build.',
                '''-- stencil_names
DELETE FROM stencils a USING stencils b
WHERE lower(a.label) = lower(b.label) AND a.id > b.id;
CREATE UNIQUE INDEX stencil_label ON stencils (lower(label));''',
                '{n} prints refer to studio 1 stencil 8 named " Ink "; studio 1 also has 3 named "ink". '
                'All prints must move to 3. Studio 2 stencil 5 named "INK" must survive.',
                'Another duplicate arrives while the index is building. Cover prevention or recovery, '
                'including how to distinguish an invalid index left by an interrupted build.'),
        Project('sound_channels',
                'PostgreSQL 16: takes(id bigint primary key, gains jsonb not null) stores a flat object '
                'of channel names to decimal gains. Populate channels(take_id bigint, name text, gain numeric, '
                'primary key(take_id,name)) from it in batches. Mirror inserts, replacements and deletes '
                'during migration. takes remains authoritative until cutover.',
                '''-- sound_channels
INSERT INTO channels
SELECT id, key, value::numeric
FROM takes CROSS JOIN LATERAL jsonb_each_text(gains)
ON CONFLICT (take_id, name) DO NOTHING;''',
                'After {n} takes switch from {{"dry":0,"wet":1}} to {{"dry":0.5}}, each must have '
                'exactly one channel, dry at 0.5. Rerunning the copy must not restore wet.',
                'An empty object produces no rows. Interleave an update to an empty object with a copy '
                'of its previous contents and show why the older copy cannot win.'),
        Project('station_days',
                'PostgreSQL 16: arrivals(id bigint primary key, seen_at timestamptz not null, zone text not null) '
                'contains valid IANA zones. Add service_day date, the local calendar day starting at 04:00 '
                'in the recorded zone. Backfill in small transactions, keep it current on edits, then index '
                '(service_day,id) for queries while ingestion continues.',
                '''-- station_days
ALTER TABLE arrivals ADD COLUMN service_day date;
UPDATE arrivals SET service_day = (seen_at - interval '4 hours')::date;
CREATE INDEX arrivals_by_day ON arrivals(service_day,id);''',
                'For {n} rows at 2025-03-09 08:15 UTC in America/New_York, expect March 9 even with '
                'the session in Pacific/Honolulu. Subtracting elapsed hours before local conversion is wrong.',
                'Two instants at the repeated 01:30 on the autumn transition must map to the same previous '
                'date. Show how to check for drift before switching reports to the new index.'),
    ),
    'postgres_concurrency': (
        Project('gallery_watch',
                'PostgreSQL 16: rooms(id int primary key) and guards(id int primary key, room int references '
                'rooms, present boolean not null). A guard may sign out only if another guard remains present '
                'in the room. Membership is fixed. Return the changed id or no row. Use READ COMMITTED.',
                '''-- gallery_watch
BEGIN;
UPDATE guards SET present = false
WHERE id = $1 AND present AND EXISTS (
  SELECT 1 FROM guards g WHERE g.room = guards.room AND g.id <> guards.id AND g.present
) RETURNING id;
COMMIT;''',
                'The last two guards in room {n} sign out on separate connections before either commits. '
                'Exactly one change may commit.',
                'A slow sign-out in another room must not block this one. Include a schedule where the '
                'first contender rolls back and the second must reconsider the state.'),
        Project('oven_queue',
                'PostgreSQL 16: trays(id bigint primary key, ready_at timestamptz, worker text, lease_until '
                'timestamptz, epoch bigint not null default 0). Claim up to $1 ready trays for worker $2 '
                'for one minute, oldest first then id. Skip busy rows. Expired claims are reusable. '
                'A late worker must not be able to finish a reassigned tray.',
                '''-- oven_queue
UPDATE trays SET worker = $2, lease_until = now() + interval '1 minute'
WHERE id IN (SELECT id FROM trays WHERE ready_at <= now() AND worker IS NULL
             ORDER BY ready_at LIMIT $1)
RETURNING *;''',
                'Two workers race for {n} slots each with twice that many ready trays. Each must obtain '
                'a disjoint batch even while the other transaction remains open.',
                'The same worker name is reused after a timeout. Demonstrate a fenced completion that '
                'deletes only the still-current claim, including the instant its lease expires.'),
        Project('dye_transfer',
                'PostgreSQL 16: vats(id int primary key, ml bigint not null check(ml >= 0)). '
                'Move positive $3 millilitres from $1 to a distinct $2. Return both final balances, '
                'or no rows and make no change if a vat is missing or funds are insufficient. '
                'Concurrent moves in opposite directions should not deadlock.',
                '''-- dye_transfer
BEGIN;
UPDATE vats SET ml = ml - $3 WHERE id = $1 AND ml >= $3 RETURNING ml;
UPDATE vats SET ml = ml + $3 WHERE id = $2 RETURNING ml;
COMMIT;''',
                'Start both vats at {n} ml. Race a 1 ml move with its inverse, then try moving 100 ml. '
                'The final total must equal the initial total and the last request must fail.',
                'A technician deletes the destination while a transfer waits. Include a two-session '
                'trace and explain where the decision becomes irreversible.'),
        Project('meter_receipt',
                'PostgreSQL 16: meters(id int primary key, units bigint not null) and receipts(token uuid '
                'primary key, meter int, delta int, result bigint). Apply a positive increment exactly once '
                'per token, returning the recorded balance on retry. Reject reuse with different arguments. '
                'An unknown meter must not consume the token.',
                '''-- meter_receipt
BEGIN;
UPDATE meters SET units = units + $3 WHERE id = $2;
INSERT INTO receipts SELECT $1, id, $3, units FROM meters WHERE id = $2
ON CONFLICT (token) DO NOTHING;
SELECT result FROM receipts WHERE token = $1;
COMMIT;''',
                '{n} connections post the same token for a 4-unit increment from 7. All should see 11 '
                'and the meter must end at 11.',
                'A later distinct increment commits before a delayed retry of the original request. '
                'The retry must still return 11. Account for a contender waiting on an uncommitted insert.'),
        Project('catalog_swap',
                'PostgreSQL 16: catalogs(id int primary key, revision bigint not null) and entries(catalog '
                'int references catalogs, sku text, primary key(catalog,sku)). Replace a catalog with a '
                'distinct text array $3 only when its revision equals $2. Bump once and return the new '
                'revision on success, otherwise leave entries untouched. Catalog id is $1.',
                '''-- catalog_swap
BEGIN;
DELETE FROM entries WHERE catalog = $1;
INSERT INTO entries SELECT $1, unnest($3::text[]);
UPDATE catalogs SET revision = revision + 1 WHERE id = $1 AND revision = $2 RETURNING revision;
COMMIT;''',
                'Two editors submit disjoint replacements at revision {n}. Only one may win. '
                'Entries must match the winner exactly, not the union of both arrays.',
                'The winner submits an empty list and a delayed loser retries. Show how the client '
                'distinguishes a successful clear from a stale revision without counting inserted rows.'),
    ),
    'go_protocol': (
        Project('ReadSpans',
                'Go: decode one run block from an io.Reader. A nonzero count byte is followed by one '
                'literal byte to repeat, and a zero count ends the block. Reject output above limit '
                'before expanding a run. Return io.EOF only before a block and io.ErrUnexpectedEOF '
                'for a truncated block. Leave the next block unread.',
                '''func ReadSpans(r io.Reader, limit int) ([]byte, error) {
    var out []byte
    var pair [2]byte
    for {
        if _, err := io.ReadFull(r, pair[:]); err != nil { return nil, err }
        if pair[0] == 0 { return out, nil }
        out = append(out, bytes.Repeat(pair[1:], int(pair[0]))...)
    }
}''',
                'Feed [{n},65,0,1,66,0] in one read with limit 20. Decode {n} copies of A and then B '
                'on a second call. The first call must not consume the second count.',
                'Try a zero literal, an empty block, a missing terminator, and a final run that crosses '
                'the limit by one byte. Separate protocol failures from transport errors.'),
        Project('ReadMosaic',
                'Go: parse one binary tile from io.Reader. Header is width and height as two little-endian '
                'uint16 values. Each row packs one bit per pixel, high bit first, padded independently '
                'with zero bits. Return packed rows. Reject zero dimensions, nonzero padding and payloads '
                'above 1 MiB. No read-ahead. Distinguish clean EOF from truncation.',
                '''func ReadMosaic(r io.Reader) ([]byte, error) {
    var dims [2]uint16
    if err := binary.Read(r, binary.LittleEndian, &dims); err != nil { return nil, err }
    buf := make([]byte, (dims[0]*dims[1]+7)/8)
    _, err := io.ReadFull(r, buf)
    return buf, err
}''',
                'Width 9 and height {n}: each row is ff 80. Preserve both bytes per row and leave '
                'a following header untouched, even on a reader returning one byte at a time.',
                'A 65535 by 65535 tile must be rejected before allocating its payload. Flip the low bit '
                'of just the last row and check the padding error independently of the size limit.'),
        Project('NextCue',
                r'Go: parse a cue from a shared *bufio.Reader. An unescaped | ends a cue. \| and \\ '
                r'decode to literal pipe and backslash. Reject any other escape. Limit the decoded cue '
                'to 4096 bytes. Return io.EOF between cues only, io.ErrUnexpectedEOF for any partial cue.',
                r'''func NextCue(r *bufio.Reader) (string, error) {
    text, err := r.ReadString('|')
    if err != nil { return "", err }
    return strings.ReplaceAll(text[:len(text)-1], `\|`, "|"), nil
}''',
                r'Input take{n}\|red|blue| must produce take{n}|red and then blue. Split immediately '
                'after the escape byte, not just at cue boundaries.',
                'An even run of backslashes precedes a real terminator. Include an empty cue, a dangling '
                'escape and a legal cue whose encoded length is greater than the decoded limit.'),
        Project('ReadCaption',
                'Go: a caption starts with one byte giving the number of Unicode code points, followed '
                'by exactly that many UTF-8 encoded runes. Decode from a shared *bufio.Reader without '
                'swallowing the next prefix. Reject invalid UTF-8 but accept an encoded replacement rune. '
                'A missing prefix is clean EOF, a missing payload is truncation.',
                '''func ReadCaption(r *bufio.Reader) (string, error) {
    size, err := r.ReadByte()
    if err != nil { return "", err }
    buf := make([]byte, int(size))
    _, err = io.ReadFull(r, buf)
    return string(buf), err
}''',
                'Prefix {n} precedes {n} copies of é, followed by a zero-length caption. Return both '
                'captions intact even if each multibyte rune is split across reads.',
                'Distinguish a valid U+FFFD from a lone continuation byte. Include a four-byte rune '
                'truncated after the third byte and specify its error classification.'),
        Project('ReadAltitude',
                'Go: decode one flight from io.ByteReader. First byte is a nonzero sample count, then '
                'one signed int8 delta per sample relative to the preceding altitude, initially zero. '
                'Byte 0x80 instead introduces an absolute unsigned big-endian uint16. Reject altitudes '
                'outside 0..60000 and report truncated flights distinctly from clean EOF.',
                '''func ReadAltitude(r io.ByteReader) ([]int, error) {
    count, err := r.ReadByte()
    if err != nil { return nil, err }
    out := make([]int, count)
    h := 0
    for i := range out {
        b, err := r.ReadByte()
        if err != nil { return nil, err }
        h += int(int8(b))
        out[i] = h
    }
    return out, nil
}''',
                'Bytes [3,128,1,0,{n},255] should decode to 256, then 256 plus {n}, then one less. '
                'Do not interpret the reset escape as a negative delta.',
                'Exercise a reset at the last sample, a cut between reset bytes, a negative first step '
                'and an altitude exactly at the ceiling. Consume no part of the next flight.'),
    ),
    'go_reader': (
        Project('Read',
                'Go: type Prefix struct { Head []byte; Body io.Reader }. Implement io.Reader to emit '
                'the remaining Head before streaming Body. The output must be independent of caller '
                'buffer size. Empty reads must not advance state. Do not copy the entire body.',
                '''func (p *Prefix) Read(dst []byte) (int, error) {
    n := copy(dst, p.Head)
    p.Head = nil
    m, err := p.Body.Read(dst[n:])
    return n + m, err
}''',
                'Head holds {n} uppercase bytes and Body holds "end". Reading with a one-byte buffer '
                'must reproduce the entire prefix followed by end, with no gaps.',
                'Use a body that blocks on first access until the prefix has been consumed and another '
                'that returns its last bytes with a non-EOF error. Account for both in the caller loop.'),
        Project('NextPage',
                'Go: type Pages struct { R io.Reader; Size int } with positive Size. NextPage must '
                'return independently owned full pages, then a short final page if needed. Deliver any '
                'bytes before the terminal error, which must be sticky on subsequent calls. You may add '
                'private fields. Bound memory per call by the page size.',
                '''func (p *Pages) NextPage() ([]byte, error) {
    b := make([]byte, p.Size)
    n, err := p.R.Read(b)
    if err != nil { return nil, err }
    return b[:n], nil
}''',
                'Size {n}, source yields {n} one-byte reads followed by one byte with io.EOF. Expect '
                'a full page, a one-byte page, then io.EOF without touching the source again.',
                'Return the final byte of a full page together with a custom error. Verify its identity '
                'on the next call. Mutating a later page must not change previously returned data.'),
        Project('Advance',
                'Go: type Cursor struct { R *bufio.Reader; Offset int64 }. Advance skips exactly k bytes '
                'unless the source ends or fails. Reject negative k, update Offset by actual bytes skipped '
                'even on failure, and report io.ErrUnexpectedEOF for short skips. Use constant extra space.',
                '''func (c *Cursor) Advance(k int) error {
    if _, err := c.R.Discard(k); err != nil { return err }
    c.Offset += int64(k)
    return nil
}''',
                'Start at offset 50 with {n} bytes left. Advance(20) must report truncation and leave '
                'the cursor at 50 plus {n}, not at 50.',
                'A source supplies a partial result and a sentinel error. Preserve that error and the '
                'offset. A zero-distance skip after failure must not trigger another underlying read.'),
        Project('ReadSection',
                'Go: type Reel struct { R io.Reader; Remaining int64 }. ReadSection copies at most '
                'Remaining bytes to dst, never touching the next section. Decrement the counter on '
                'partial reads, propagate non-EOF failures, distinguish an early EOF from a normal '
                'section end, and support very large lengths on 32-bit machines.',
                '''func (s *Reel) ReadSection(dst []byte) (int, error) {
    if s.Remaining <= 0 { return 0, io.EOF }
    n, err := s.R.Read(dst)
    if err == nil { s.Remaining -= int64(n) }
    return n, err
}''',
                'A {n}-byte section is followed by a footer. With a 64-byte destination return only '
                'the section, then EOF. A separate footer reader must still see the complete footer.',
                'Compare delivering the last bytes with EOF against delaying EOF until the next call. '
                'Repeat with the source one byte too short. Show the final Remaining in each case.'),
        Project('DrainTo',
                'Go: type Spool struct { R io.Reader }. DrainTo(w io.Writer) streams the unread suffix '
                'and returns bytes written this call and an error. Support resuming after short writes, '
                'retaining unwritten bytes before reading again. Handle data paired with a read error. '
                'You may add private fields, using at most 32 KiB of payload storage.',
                '''func (s *Spool) DrainTo(w io.Writer) (int64, error) {
    buf := make([]byte, 32768)
    return io.CopyBuffer(w, s.R, buf)
}''',
                'The source returns 64 bytes at once. The sink accepts {n} bytes then fails. A new sink '
                'must receive the remaining bytes on retry, not an empty stream.',
                'The source returns a custom error with the buffered bytes. A short write without an '
                'error must report io.ErrShortWrite first. Surface the pending read error after draining.'),
    ),
    'project': (
        Project('plan_build',
                'Python 3.11: plan_build(deps, targets) takes a dict of build names to prerequisite lists '
                'and a list of targets. Return sorted parallel stages for just the reachable subgraph, '
                'scheduling each job as early as possible. Reject missing jobs and report a concrete '
                'cycle path. A deep chain must not require changing the recursion limit.',
                '''def plan_build(deps, targets):
    stages = []
    done = set()
    while set(targets) - done:
        ready = sorted(k for k in deps if k not in done and set(deps[k]) <= done)
        if not ready:
            raise ValueError("cycle")
        done.update(ready)
        stages.append(ready)
    return stages''',
                'A target needs {n} independent jobs, all depending on a shared compiler. An unrelated '
                'leaf is present. Expect only compiler, then the {n} jobs, then target, in three stages.',
                'Include a disconnected cycle, a reachable cycle with an acyclic downstream node and '
                'a repeated prerequisite. The error path must follow real dependency edges.'),
        Project('publish_manifest',
                'Python 3.11 on POSIX: publish_manifest(path, records) validates an iterable of dicts '
                'with unique string ids and writes one UTF-8 JSON object per line. Reject non-finite '
                'numbers. Readers must see the old file or the entire new file, even if iteration fails. '
                'Use memory proportional to ids plus the largest record and clean up temporary files.',
                '''def publish_manifest(path, records):
    with open(path, "w", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record) + "\\n")''',
                'After {n} valid records a generator raises OSError. Existing manifest bytes must remain '
                'unchanged and the directory must contain no new files.',
                'Two publishers run at once on a path outside the default temp filesystem. Last complete '
                'replace wins. Distinguish atomic visibility from crash durability in the explanation.'),
        Project('merge_patches',
                'Python 3.11: merge_patches(text, edits) receives unordered (start, stop, replacement) '
                'triples in original Python string offsets. Apply half-open spans simultaneously, rejecting '
                'out-of-bounds or overlapping replacements. Insertions at one boundary retain input order '
                'and precede a replacement beginning there. Reject insertions strictly inside a replacement.',
                '''def merge_patches(text, edits):
    for start, stop, value in sorted(edits):
        text = text[:start] + value + text[stop:]
    return text''',
                'Insert {n} letters at offset 0 in "abcd" and delete [2,4). The result is the letters '
                'followed by "ab". Offsets must not shift after the first edit.',
                'Put two insertions in reverse lexical order at the shared boundary of adjacent '
                'replacements. Include non-ASCII text and a very long suffix that should be copied only once.'),
        Project('replica_view',
                'Python 3.11: replica_view(streams) lazily merges iterators sorted by document id, each '
                'yielding (id, version, value). Emit one (id, value) per live document in id order. '
                'Highest integer version wins; ties prefer the earlier stream, then the earlier record. '
                'None is a tombstone. Keep at most constant state per stream.',
                '''def replica_view(streams):
    latest = {}
    for stream in streams:
        for key, version, value in stream:
            if value is not None:
                latest[key] = value
    yield from sorted(latest.items())''',
                'The first stream has document {n} at version 8 with value None. A later stream has '
                'version 7 with value "stale". No record for {n} may appear.',
                'Compare two records of the same version with incomparable dict payloads. Also consume '
                'only the first result of an unbounded stream of increasing document ids.'),
        Project('sweep_rooms',
                'Python 3.11: sweep_rooms(bookings) takes unsorted (room, start, stop) integer triples '
                'with start < stop. Return maximal half-open spans when the number of distinct occupied '
                'rooms reaches its global maximum, sorted by start. Adjacent spans coalesce even when '
                'the occupants change. Empty input returns []. Avoid iterating over individual ticks.',
                '''def sweep_rooms(bookings):
    counts = {}
    for room, start, stop in bookings:
        for t in range(start, stop):
            counts[t] = counts.get(t, 0) + 1
    peak = max(counts.values())
    return [(t, t + 1) for t in counts if counts[t] == peak]''',
                'Room 1 has {n} identical bookings [0,5) and room 2 one booking [3,7). Return only '
                '[(3,5)] even though room 1 appears repeatedly.',
                'Use negative ticks, a gap of a trillion ticks and simultaneous arrivals and departures. '
                'A booking wholly contained in another for the same room must not change the result.'),
    ),
}


def _tool(name: str, description: str, **fields: str) -> dict:
    schema = {'type': 'object', 'additionalProperties': False, 'required': list(fields),
              'properties': {key: {'type': 'string', 'description': text} for key, text in fields.items()}}
    return {'type': 'function', 'function': {'name': name, 'description': description, 'parameters': schema}}


TOOLS = [
    _tool('search_code', 'Find literal text in project files.', query='Text to locate'),
    _tool('read_file', 'Read a UTF-8 project file.', path='Project-relative path'),
    _tool('replace_text', 'Replace a unique exact match in a project file.', path='Project-relative path',
          before='Original text', after='Replacement text'),
    _tool('run_tests', 'Run one test file and return its report.', path='Project-relative test path'),
]


def _agent(task: Task | Project, mode: int, path: str, test_path: str, source: str, test: str) -> list:
    requests = (
        f'Read {path} before changing it. Fix {task.name} and run {test_path}.',
        f'Find the definition of {task.name} in this project and patch it. The failing test is in {test_path}.',
        f'Reproduce the failure in {test_path} first. Trace it to the implementation and make a minimal fix.',
        f'Locate {task.name}, inspect its callers and explain the bug in {test_path}. Do not edit files.',
        f'Patch {path} in place. Keep the public interface and verify against {test_path}.',
        f'Investigate {test_path}. Run it first, then inspect {path} and fix the root cause.',
        f'Find {task.name} and fix the failing case in {test_path}. Add a second regression case.',
    )
    messages = [{'role': 'user', 'content': f'{requests[mode]}\n{task.contract}\nRegression: {test}'}]

    def exchange(name: str, result: str, **arguments: str) -> None:
        call = {'id': f'call_{len(messages)}', 'type': 'function',
                'function': {'name': name, 'arguments': arguments}}
        messages.append({'role': 'assistant', 'content': '', 'tool_calls': [call]})
        messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': result})

    if mode in (3, 6):
        exchange('search_code', f'{path}:1:{source.splitlines()[0]}\n{test_path}: {test}', query=task.name)
    if mode == 5:
        exchange('run_tests', f'FAILED {test_path}\n{test}', path=test_path)
    if mode in (4, 5, 6):
        exchange('read_file', source, path=path)
    return messages


def _long(task: Task, mode: int, n: int, path: str, test_path: str, source: str, test: str) -> str:
    if path.endswith('.py'):
        adapter = f'''from {task.name} import {task.name}


def execute(record):
    value = {task.name}(*record["args"])
    return {{"id": record["id"], "value": value}}


def batch(records):
    return [execute(record) for record in records]'''
        runner = '''import json
import sys
from adapter import batch


def main():
    records = [json.loads(line) for line in sys.stdin if line.strip()]
    for result in batch(records):
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()'''
        tests = f'''import json
from pathlib import Path
from adapter import batch
from {task.name} import {task.name}


def test_direct():
    {test}


def test_replay():
    path = Path(__file__).with_name("replay.jsonl")
    cases = [json.loads(line) for line in path.read_text().splitlines()]
    expected = [{{"id": c["id"], "value": c["want"]}} for c in cases]
    assert batch(cases) == expected'''
    else:
        adapter = f'''import {{ {task.name} }} from './{path}';

export function execute(record) {{
  const value = {task.name}(...record.args);
  return {{ id: record.id, value }};
}}

export function batch(records) {{
  return records.map(execute);
}}'''
        runner = '''import { createInterface } from 'node:readline';
import { batch } from './adapter.mjs';

const input = createInterface({ input: process.stdin });
const records = [];
for await (const line of input) {
  if (line.trim()) records.push(JSON.parse(line));
}
for (const result of batch(records)) {
  console.log(JSON.stringify(result));
}'''
        tests = f'''import assert from 'node:assert/strict';
import {{ readFileSync }} from 'node:fs';
import {{ batch }} from './adapter.mjs';
import {{ {task.name} }} from './{path}';

{test}
const text = readFileSync(new URL('./replay.jsonl', import.meta.url), 'utf8');
const cases = text.trim().split('\\n').map(line => JSON.parse(line));
const expected = cases.map(c => ({{ id: c.id, value: c.want }}));
assert.deepEqual(batch(cases), expected);'''
    fixtures = []
    for size in range(2, n + 7):
        args, want = task.example(size)
        fixtures.append(json.dumps({'id': f'row-{size}', 'args': args, 'want': want}, ensure_ascii=False))
    suffix = Path(path).suffix
    files = [(path, source), (f'adapter{suffix}', adapter), (f'cli{suffix}', runner),
             (test_path, tests), ('replay.jsonl', '\n'.join(fixtures))]
    if mode:
        files.reverse()
        request = 'Also make the CLI emit each result as soon as its line arrives, without changing the batch API.'
    else:
        request = 'Also make the CLI skip invalid JSON lines, reporting their 1-based line numbers to stderr. Keep processing later records.'
    context = '\n\n'.join(f'--- {name} ---\n{text}' for name, text in files)
    return (f'The replay suite fails after a library change. {task.contract}\n{context}\n\n'
            f'Fix {task.name} without modifying the fixtures. {request} Show only the changed hunks.')


LANGUAGES = ('Python 3.11', 'JavaScript (Node.js)', 'strict TypeScript', 'Go', 'Rust', 'Swift',
             'Java 21', 'Kotlin', 'C#', 'Ruby')
EDITS = (
    'Apply the smallest fix and return a unified diff.',
    'Refactor for readability and fix the edge case. Keep the signature. Return the replacement function.',
    'Correct this without mutating arguments. Add a regression test and a distinct boundary case.',
    'Extract a pure helper for the core rule and fix the behavior. Keep the public function as the entry point.',
)
DEBUG = ('Explain the failing assertion, then show a minimal patch.',
         'Trace this failure. Identify the faulty assumption and give another input that exposes it before proposing a fix.')
# A prefix of five covers every kind. Each full cycle has the requested 35/25/20/10/10 mix.
CYCLE = ('agent code edit debug long agent code agent edit code agent debug agent code edit agent long code edit agent').split()
WEIGHTS = Counter(CYCLE)
SIZES = range(2, 12)
DOMAINS = {'general': TASKS, **PROJECTS}
# Each ten draws of a kind give five to the multilingual tasks and one
# to each project domain. Draw a partial round without replacement.
DOMAIN_CYCLE = ('general',) * 5 + tuple(PROJECTS)
MAX_COUNT = sum(map(len, DOMAINS.values())) * len(SIZES) * len(CYCLE)


PROJECT_CODE = (
    'Write a complete implementation and a runnable regression test.',
    'Implement this with a small example for callers. Specify what a caller sees on failure.',
    'Write the implementation and a test for the example. Also handle this boundary:',
    'Give a reference implementation. Explain the invariant and the largest temporary storage it needs.',
    'Write the code and a test that would catch a plausible broken implementation. Also cover:',
)
PROJECT_EDITS = (
    'Return the smallest correct unified diff.',
    'Replace this implementation. Keep the public interface and explain how you avoid partial results on failure.',
    'Fix the defect and include a regression test plus a separate test for this case:',
    'Refactor the implementation to make its invariants explicit. Include the following requirement:',
)
INTEGRATION = {
    'postgres_migration': '''Operations notes
The runner normally wraps each file in BEGIN/COMMIT. Mark exceptions explicitly and supply the
order of files, including any repeated step. Connections are pooled. A batch cannot rely on its
previous connection surviving. Deployments can stop between commits or lose a commit response.
A replica serves reports; avoid one giant transaction. No maintenance window is available.
Use a short lock timeout for catalog changes and separate validation from installation when possible.
Describe a progress query that distinguishes an empty batch from a completed migration.
Call out when it is safe to retire the previous client and which rollback steps would lose data.''',
    'postgres_concurrency': '''Client contract
Two independent pooled connections start at READ COMMITTED. No session state survives a request.
Use explicit transactions. If using a function, include its definition and invocation. State what
the client does with an empty result, a lock wait, a constraint violation and a transaction abort.
The test driver can pause either connection between statements and can wait for a blocked backend.
Do not use sleeps as synchronization. Include seed data, an interleaving that fails on the old
implementation, and checks from a fresh connection after both clients finish. Do not retry a
partially committed operation. Explain which rows conflict and which independent requests proceed.''',
    'go_protocol': '''Transport tests
The existing harness takes a wire image and an integer cut. It calls the decoder repeatedly on
the same stream, using a single buffered adapter if required. Test every cut, including inside
a multi-byte value. A second valid message immediately follows the first. Distinguish a valid
empty result, a partial message, and clean end of stream. Here is the current happy-path helper:
    func link(wire []byte, cut int) io.Reader {
        return io.MultiReader(bytes.NewReader(wire[:cut]), bytes.NewReader(wire[cut:]))
    }
Also run with testing/iotest.OneByteReader and testing/iotest.DataErrReader. For malformed input,
state whether resynchronization is possible. No goroutines, timeouts, seek or whole-stream reads.''',
    'go_reader': '''Reader harness
Production data arrives over pipes. A read may return fewer bytes than requested or data and
an error together. The adapter does not own the underlying stream. Do not close or rewind it.
One test helper attaches a sentinel to the final payload:
    type tail struct { data []byte; err error }
    func (t *tail) Read(p []byte) (int, error) {
        n := copy(p, t.data)
        t.data = t.data[n:]
        if len(t.data) == 0 { return n, t.err }
        return n, nil
    }
Compare that trace with separate reads for data and terminal error. Record what the client
observes after each call, including any pending bytes. Add a test that detects an extra underlying
read at a point where the implementation already knows the answer. Do not depend on timing.''',
    'project': '''Integration constraints
The public entry point is called by a batch worker that retries failed jobs in the same process.
It keeps input objects for diagnostics and compares output from independent runs. Do not store
mutable state on the function, mutate caller-owned collections or depend on set iteration order.
Inputs described as iterators are one-shot and may throw partway through traversal. Use a test
double that fails on an unintended second traversal where relevant. Include a small, independent
oracle for bounded cases and compare it with the optimized implementation over deterministic
examples. Keep large stress cases separate from the reference algorithm. Document which quantities
determine peak memory and explain the main bottleneck with a concrete adversarial input.''',
}


def _project_prompt(domain: str, task: Project, kind: str, variant: int) -> dict:
    mode, size = divmod(variant, len(SIZES))
    case = f'{task.name}: {task.regression.format(n=SIZES[size])}'
    row = {'kind': kind, 'group': task.name, 'domain': domain}
    suffix = 'sql' if domain.startswith('postgres_') else 'go' if domain.startswith('go_') else 'py'
    path, test_path = f'{task.name}.{suffix}', f'{task.name}.spec'
    if kind == 'agent':
        messages = _agent(task, mode, path, test_path, task.source, case)
        return dict(row, messages=messages, tools=TOOLS)
    if kind == 'code':
        instruction = PROJECT_CODE[mode]
        if mode in (2, 4):
            instruction += ' ' + task.boundary
        interface = task.source.splitlines()[0] if suffix == 'go' else task.name
        request = f'{instruction}\n{task.contract}\nEntry point: {interface}\nExample: {case}'
    else:
        if kind == 'long':
            instruction = ('Review the failing implementation and return a patch plus integration tests.',
                           'Replace the implementation and build a reproducible failure trace for the old version.')[mode]
            instruction += f'\n{INTEGRATION[domain]}\nAdditional scenario: {task.boundary}'
        elif kind == 'edit':
            instruction = PROJECT_EDITS[mode]
            if mode >= 2:
                instruction += ' ' + task.boundary
        else:
            instruction = DEBUG[mode]
        request = f'{instruction}\n{task.contract}\n\n{path}:\n{task.source}\n\n{test_path}:\n{case}'
    return dict(row, messages=[{'role': 'user', 'content': request}])


def _prompt(task: Task, kind: str, variant: int) -> dict:
    option, size = divmod(variant, len(SIZES))
    n = SIZES[size]
    args, want = task.example(n)
    signature = f'{task.name}({task.params})'
    row = {'kind': kind, 'group': task.name, 'domain': 'general'}
    if kind == 'code':
        request = (f'Implement {signature} in {LANGUAGES[option]} with no external packages. {task.contract}\n'
                   f'Example positional arguments in JSON: {json.dumps(args, ensure_ascii=False)}\n'
                   f'Expected result: {json.dumps(want, ensure_ascii=False)}\n'
                   'Use native types, not a JSON parser. Include a runnable example.')
    else:
        mode, js = divmod(option, 2)
        if js:
            path, test_path = f'{task.name}.mjs', f'{task.name}.test.mjs'
            source = f'export function {signature} {{\n{indent(task.javascript, "  ")}\n}}'
            call = f'{task.name}({", ".join(json.dumps(arg, ensure_ascii=False) for arg in args)})'
            test = f'assert.deepEqual({call}, {json.dumps(want, ensure_ascii=False)});'
        else:
            path, test_path = f'{task.name}.py', f'test_{task.name}.py'
            source = f'def {signature}:\n{indent(task.python, "    ")}'
            call = f'{task.name}({", ".join(map(repr, args))})'
            test = f'assert {call} == {want!r}'
        if kind == 'agent':
            messages = _agent(task, mode, path, test_path, source, test)
            return dict(row, messages=messages, tools=TOOLS)
        if kind == 'long':
            request = _long(task, mode, n, path, test_path, source, test)
        else:
            instruction = EDITS[mode] if kind == 'edit' else DEBUG[mode]
            request = f'{instruction}\n{task.contract}\n\n{path}:\n{source}\n\n{test_path}:\n{test}'
    return dict(row, messages=[{'role': 'user', 'content': request}])


def prompts(count: int, seed: int) -> Iterator[dict]:
    if not 1 <= count <= MAX_COUNT:
        raise ValueError(f'count must be between 1 and {MAX_COUNT}')
    rng = Random(seed)
    cycles, tail = divmod(count, len(CYCLE))
    selected = []
    for kind, weight in WEIGHTS.items():
        rounds, remainder = divmod(cycles * weight + CYCLE[:tail].count(kind), len(DOMAIN_CYCLE))
        tail_domains = Counter(rng.sample(DOMAIN_CYCLE, remainder))
        for domain, tasks in DOMAINS.items():
            total = rounds * DOMAIN_CYCLE.count(domain) + tail_domains[domain]
            per_task, extra = divmod(total, len(tasks))
            variants = range(weight * len(SIZES) * (2 if domain == 'general' else 1))
            for i, task in enumerate(rng.sample(tasks, len(tasks))):
                for variant in rng.sample(variants, per_task + (i < extra)):
                    selected.append((domain, task, kind, variant))
    rng.shuffle(selected)
    return (_prompt(task, kind, variant) if isinstance(task, Task)
            else _project_prompt(domain, task, kind, variant)
            for domain, task, kind, variant in selected)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--count', type=int, default=1000, help=f'number of prompts (1 to {MAX_COUNT})')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    try:
        rows = prompts(args.count, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    except OSError as exc:
        parser.error(str(exc))
    print(f'Wrote {args.count} prompts to {args.output}')


if __name__ == '__main__':
    main()
