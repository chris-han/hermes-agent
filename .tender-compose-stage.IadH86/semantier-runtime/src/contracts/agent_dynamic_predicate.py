"""Pure, advisory next-action selection over explicitly bound tri-state facts.

This module does not fetch facts, authenticate their sources or authorize actions.
"""
from __future__ import annotations

from typing import Any


class ProposalError(ValueError):
    def __init__(self, code: str, path: str, clarification: str):
        super().__init__(code)
        self.code, self.path, self.clarification = code, path, clarification


def _error(code: str, path: str, message: str):
    raise ProposalError(code, path, message)


def route_next_action(proposal: dict[str, Any], *, allowed_actions: set[str], allowed_sources: set[str] | None = None) -> dict[str, Any]:
    """Validate all expressions, then resolve priority without coercing UNKNOWN."""
    try:
        if not isinstance(proposal, dict) or set(proposal) != {'observations', 'actions'}:
            _error('INVALID_PROPOSAL', '$', 'Provide observations and actions.')
        observations, actions = proposal['observations'], proposal['actions']
        if not isinstance(observations, dict) or len(observations) > 64:
            _error('INVALID_OBSERVATION', 'observations', 'Provide at most 64 named observations.')
        for name, binding in observations.items():
            path = f'observations.{name}'
            if not isinstance(name, str) or not name.isascii() or not name.isidentifier():
                _error('INVALID_OBSERVATION', path, 'Use an ASCII fact identifier.')
            if not isinstance(binding, dict) or set(binding) != {'value', 'source_ref'}:
                _error('UNBOUND_SOURCE', path, 'Declare value and source_ref for this fact.')
            if not isinstance(binding['source_ref'], str) or not binding['source_ref'].strip():
                _error('UNBOUND_SOURCE', path, 'Supply the observation producer reference.')
            if allowed_sources is not None and binding['source_ref'] not in allowed_sources:
                _error('UNKNOWN_SOURCE', path + '.source_ref', 'Use an available task observation source.')
            if binding['value'] is not None and type(binding['value']) is not bool:
                _error('INVALID_OBSERVATION', path, 'Value must be true, false, or null.')
        if not isinstance(actions, list) or not 1 <= len(actions) <= 32:
            _error('INVALID_PROPOSAL', 'actions', 'Provide one to 32 conditional actions.')
        seen = set()
        for i, action in enumerate(actions):
            path = f'actions[{i}]'
            if not isinstance(action, dict) or set(action) != {'name', 'priority', 'guard'}:
                _error('INVALID_PROPOSAL', path, 'Supply name, integer priority and guard.')
            name = action['name']
            if not isinstance(name, str) or name not in allowed_actions:
                _error('ACTION_NOT_ALLOWED', path + '.name', 'Choose an action in the task contract.')
            if name in seen:
                _error('DUPLICATE_ACTION', path + '.name', 'Declare each action once.')
            seen.add(name)
            if type(action['priority']) is not int or not 0 <= action['priority'] <= 1000:
                _error('INVALID_PRIORITY', path + '.priority', 'Supply a nonnegative integer priority.')

        active_ids: set[int] = set()
        budget = [256]
        def evaluate(expr, path, depth=0):
            budget[0] -= 1
            if budget[0] < 0:
                _error('EXPRESSION_UNDEFINED', path, 'Reduce the total expression size.')
            if depth > 16 or not isinstance(expr, dict) or len(expr) != 1:
                _error('EXPRESSION_UNDEFINED', path, 'Use one bounded ref, not, and, or expression.')
            ident = id(expr)
            if ident in active_ids:
                _error('EXPRESSION_UNDEFINED', path, 'Remove cyclic expression references.')
            active_ids.add(ident)
            try:
                op, value = next(iter(expr.items()))
                if op == 'ref':
                    if not isinstance(value, str) or value not in observations:
                        _error('UNBOUND_PREDICATE', path + '.' + str(value), 'Bind this exact fact to a source; do not infer its meaning from its name.')
                    return observations[value]['value']
                if op == 'not':
                    item = evaluate(value, path + '.not', depth + 1)
                    return None if item is None else not item
                if op not in {'and', 'or'} or not isinstance(value, list) or not 2 <= len(value) <= 16:
                    _error('EXPRESSION_UNDEFINED', path, 'Use ref, not, and, or with valid operands.')
                parts = [evaluate(v, f'{path}.{op}[{i}]', depth + 1) for i, v in enumerate(value)]
                if op == 'and':
                    return False if False in parts else None if None in parts else True
                return True if True in parts else None if None in parts else False
            finally:
                active_ids.remove(ident)

        evaluated = [{'name': a['name'], 'priority': a['priority'],
                      'value': evaluate(a['guard'], f'actions[{i}].guard')}
                     for i, a in enumerate(actions)]
        true_actions = [a for a in evaluated if a['value'] is True]
        unknown_actions = [a for a in evaluated if a['value'] is None]
        if true_actions:
            first = min(a['priority'] for a in true_actions)
            winners = [a for a in true_actions if a['priority'] == first]
            if len(winners) > 1:
                _error('AMBIGUOUS_NEXT_ACTION', 'actions', 'Assign explicit distinct priority to simultaneously true actions.')
            if any(a['priority'] <= first for a in unknown_actions):
                return {'action': 'UNKNOWN', 'reason': 'SEMANTIC_UNKNOWN', 'evaluated': evaluated}
            return {'action': winners[0]['name'], 'reason': 'SELECTED', 'evaluated': evaluated}
        if unknown_actions:
            return {'action': 'UNKNOWN', 'reason': 'SEMANTIC_UNKNOWN', 'evaluated': evaluated}
        return {'action': 'UNKNOWN', 'reason': 'NO_MATCH', 'evaluated': evaluated}
    except ProposalError as exc:
        return {'error': {'code': exc.code, 'path': exc.path, 'clarification': exc.clarification}}
