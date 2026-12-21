"""Proposal-only native replay fixtures for partial micro-pipeline commits.

No target predictions are replayed. Each real target still executes; the known
T1 sequence only constructs proposals that force a declared accepted prefix.
"""
import struct

VOCAB = 248320
RECORD = struct.Struct('<3q7i')
GROUP_ROWS = {2: (2,), 3: (3,), 4: (2, 2), 5: (3, 2),
              6: (2, 2, 2), 7: (3, 2, 2), 8: (2, 2, 2, 2)}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def payload(ids, tokens, width, accepted_eos=False):
    """Cycle keep lengths 1..width; optionally accept EOS as the final draft.

    Ordinary windows have a deliberate first mismatch after keep-1 accepted
    drafts, except full-width windows which accept every draft. For EOS, reserve
    one final window with EOS at row width-1. All its drafts match, but canonical
    commit keeps only width-1 input rows: the EOS input and its bonus are dropped.
    This proves EOS truncation without assuming any target token after EOS.
    """
    need(type(width) is int and width in GROUP_ROWS, 'width must be 2..8')
    need(ids and len(tokens) >= 2, 'nonempty prompt and two target outputs required')
    need(all(type(t) is int and 0 <= t < VOCAB for t in (*ids, *tokens)), 'invalid token ID')
    need(len(ids) + len(tokens) + width < 350000, 'fixture exceeds context')
    need(not accepted_eos or len(tokens) >= width, 'EOS case shorter than forced width')
    need(not accepted_eos or tokens[-1] not in tokens[:-1], 'EOS already appeared')
    data, records, j, cycle = bytearray(), [], 0, 0
    end = len(tokens) - 1
    final_anchor = len(tokens) - width if accepted_eos else end
    while j < end:
        eos_window = accepted_eos and j == final_anchor
        keep = width - 1 if eos_window else min(cycle % width + 1, final_anchor - j)
        need(keep > 0, 'non-progressing replay fixture')
        accepted = width - 1 if eos_window else keep - 1
        proposed = [0] * 7
        for k in range(accepted):
            proposed[k] = tokens[j + k + 1]
        if accepted < width - 1:
            proposed[accepted] = (tokens[j + accepted + 1] + 1) % VOCAB
        data.extend(RECORD.pack(len(ids) + j, tokens[j], width, *proposed))
        records.append({'position': len(ids) + j, 'kept_rows': keep,
                        'accepted_drafts': accepted, 'offered': width - 1,
                        'accepted_eos_then_truncated': eos_window})
        j += keep
        cycle += 1
    return bytes(data), {'width': width, 'expected_group_rows': list(GROUP_ROWS[width]),
                         'windows': len(records), 'records': records,
                         'accepted': sum(r['accepted_drafts'] for r in records),
                         'offered': sum(r['offered'] for r in records),
                         'canonical_L': len(ids) - 1 + len(tokens),
                         'target_oracle_live': True,
                         'proposal_generation_latency_claim': False}
