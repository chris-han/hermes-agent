"""Private exec entry. No agent/config imports before adopted process authority.

stdin is the owner's bounded bootstrap/control pipe; a duplicate of stdout is
reserved for framed events before runtime imports redirect ordinary output.
Neither assignment secrets nor launch credentials appear in argv or logs.
"""
# Spawned as a bare ``sys.executable -m``: in a PM install that interpreter carries no dependencies
# until hermes_bootstrap selects the committed environment, so it must be the first import.
try:
    import hermes_bootstrap
except ModuleNotFoundError as exc:
    if exc.name != "hermes_bootstrap":
        raise

import json
import logging
import os
import re
from pathlib import Path
import sys
import threading

logger = logging.getLogger(__name__)

MAX_FRAME = 4 * 1024 * 1024
# Toolsets a managed worker turn never offers (subtracted last, so the tool_search bridge and a
# restored tools[] pin drop them too): delegate_task's child has no owner registration here.
WORKER_DISABLED_TOOLSETS = ('delegation',)
BOOTSTRAP_FIELDS = {'version', 'home', 'scope', 'policy', 'api_key', 'text', 'route', 'user_id', 'chat_id',
                    'turn_author', 'safe_mode', 'ignore_user_config'}
# The bounded run_conversation fields a turn receipt keeps (outcome, exit reason, tokens, cost,
# model): what the in-process projection commits and ``-z --usage-file`` reads.
RESULT_FIELDS = ('final_response', 'failed', 'interrupted', 'completed', 'partial', 'error', 'turn_exit_reason',
                 'api_calls', 'model', 'provider', 'prompt_tokens', 'completion_tokens', 'total_tokens',
                 'cache_read_tokens', 'cache_write_tokens', 'reasoning_tokens',
                 'estimated_cost_usd', 'cost_status', 'cost_source', 'service_tier', 'failure_reason',
                 'session_id', 'requested_model', 'served_model', '_turn_input_tokens', '_turn_output_tokens')


def result_frame(result):
    """Worker side: the receipt fields of ``run_conversation``'s result, scalars only, text bounded."""
    return {k: (v[:4096] if isinstance(v, str) and k != 'final_response' else v) for k, v in result.items()
            if k in RESULT_FIELDS and (v is None or type(v) in (bool, int, float, str))}


def accept_result(result):
    """Owner side of the worker's result frame: ``(result, usage)`` in the in-process turn's shape
    (gateway projection: prompt/completion tokens as input/output), or ValueError."""
    if (not isinstance(result, dict) or set(result) - set(RESULT_FIELDS) or not isinstance(result.get('final_response'), str)
            or any(not (value is None or type(value) in (bool, int, float) or (isinstance(value, str) and len(value) <= 4096))
                   for key, value in result.items() if key != 'final_response')):
        raise ValueError('invalid_worker_result')
    accepted = dict(result)
    turn_in, turn_out = accepted.pop('_turn_input_tokens', None), accepted.pop('_turn_output_tokens', None)
    if any(value is not None and (type(value) is not int or value < 0) for value in (turn_in, turn_out)):
        raise ValueError('invalid_worker_result')
    incoming, outgoing = accepted.pop('prompt_tokens', None), accepted.pop('completion_tokens', None)
    if incoming is None and outgoing is None:
        return accepted, {}
    usage = {'input_tokens': incoming or 0 if turn_in is None else turn_in,
             'output_tokens': outgoing or 0 if turn_out is None else turn_out}
    usage['total_tokens'] = usage['input_tokens'] + usage['output_tokens']
    accepted.update(input_tokens=incoming or 0, output_tokens=outgoing or 0)
    return accepted, usage


def read_frame(stream):
    line = stream.readline(MAX_FRAME + 1)
    if not line:
        raise EOFError('managed_worker_pipe_closed')
    if len(line) > MAX_FRAME or not line.endswith(b'\n'):
        raise ValueError('managed_worker_frame_too_large')
    frame = json.loads(line)
    if not isinstance(frame, dict):
        raise ValueError('invalid_managed_worker_frame')
    return frame


def encode_frame(frame):
    data = json.dumps(frame, ensure_ascii=True, allow_nan=False, separators=(',', ':')).encode() + b'\n'
    if len(data) > MAX_FRAME:
        raise ValueError('managed_worker_frame_too_large')
    return data


def validate_bootstrap(frame):
    if set(frame) - {'attachments_v1', 'sessiondb_transport', 'request_identity', 'social_draft_qualification'} != BOOTSTRAP_FIELDS or frame['version'] != 1:
        raise ValueError('invalid_managed_worker_bootstrap')
    scope = frame['scope']
    fields = {'session_id', 'execution_id', 'generation', 'pid', 'epoch'}
    transport = frame.get('sessiondb_transport', 'local')
    if transport == 'local':
        fields |= {'profile_id', 'birth', 'secret'}
    elif transport != 'cloud-owner':
        raise ValueError('invalid_managed_worker_bootstrap')
    if (not isinstance(scope, dict) or set(scope) != fields or scope['pid'] != os.getpid()
            or (transport == 'local' and scope['profile_id'] != frame['home'])
            or not Path(frame['home']).is_absolute()
            or not isinstance(frame['policy'], dict)
            or any(not isinstance(frame[k], str) for k in ('text', 'route', 'user_id', 'chat_id'))
            or type(frame['safe_mode']) is not bool or type(frame['ignore_user_config']) is not bool
            or (frame['safe_mode'] and not frame['ignore_user_config'])
            or (frame['api_key'] is not None and not isinstance(frame['api_key'], str))):
        raise ValueError('invalid_managed_worker_bootstrap')
    if 'social_draft_qualification' in frame and (transport != 'cloud-owner'
            or frame['social_draft_qualification'] is not True):
        raise ValueError('invalid_managed_worker_bootstrap')
    if transport == 'cloud-owner' and (
        not isinstance(scope['session_id'], str) or not re.fullmatch(r'[A-Za-z0-9_.:-]+', scope['session_id'])
        or not isinstance(scope['execution_id'], str) or not re.fullmatch(r'cloud:[a-f0-9]{32}', scope['execution_id'])
        or type(scope['epoch']) is not int or scope['epoch'] < 1
        or type(scope['generation']) is not int or scope['generation'] < 0
    ):
        raise ValueError('invalid_cloud_worker_scope')
    if transport == 'cloud-owner':
        from urllib.parse import urlsplit
        selected = frame['policy']
        if (set(selected) != {'model', 'account_id', 'revision', 'origin', 'cwd'}
                or any(not isinstance(value, str) or not value for value in selected.values())
                or frame['api_key'] is not None or not Path(selected['cwd']).is_absolute()
                or frame.get('attachments_v1') is not None
                or not isinstance(frame.get('request_identity'), str)
                or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', frame['request_identity'])):
            raise ValueError('invalid_cloud_worker_policy')
        try:
            origin = urlsplit(selected['origin'])
            port = origin.port
        except ValueError:
            raise ValueError('invalid_cloud_worker_policy') from None
        loopback = origin.hostname in {'localhost', '127.0.0.1', '::1'}
        if ((origin.scheme != 'https' and not (origin.scheme == 'http' and loopback))
                or not origin.hostname or origin.username is not None or origin.password is not None
                or origin.path or origin.query or origin.fragment or port == 0):
            raise ValueError('invalid_cloud_worker_policy')
    from agent.turn_author import parse_turn_author
    if frame['turn_author'] is not None and (not isinstance(frame['turn_author'], dict)
                                            or parse_turn_author(frame['turn_author']) is None):
        raise ValueError('invalid_managed_worker_bootstrap')
    return frame


def bind_worker_policy(frame):
    """Freeze the owner's assignment process-wide before any config/provider/agent import.

    The session's frozen config (never the live profile file) is what every config reader in
    this process returns afterwards, so a profile edit after creation cannot reshape it (MCP
    server definitions included). Ordinary sessions keep plugins, MCP and hooks; bypass sessions
    also bind the safe / ignore-user-config policy.
    """
    config = json.loads(frame['policy']['config_json'])
    if not frame['ignore_user_config']:
        from agent.safe_worker_policy import _bind_worker_config
        _bind_worker_config(config)
        return
    from agent.safe_worker_policy import _bind_safe_worker_policy
    _bind_safe_worker_policy(safe_mode=frame['safe_mode'], ignore_user_config=True, config=config)


class WorkerChannel:
    def __init__(self, stream):
        self.stream = stream
        self.lock = threading.Lock()

    def send(self, kind, **payload):
        data = encode_frame({'type': kind, **payload})
        with self.lock:
            self.stream.write(data)
            self.stream.flush()


_INTERRUPTED = object()
# The owner's control pipe closing under a live worker means the owner died (a closing owner
# signals the worker itself). The agent is interrupted at once; cooperative tools get this long.
ORPHAN_GRACE_SECONDS = 10


def _die_with_owner():
    """Then end this worker and, on POSIX, every descendant still in its process group: the owner
    spawns it as a group leader (``start_new_session``). Tools that open their own session (the
    terminal tool, background processes meant to outlive the turn) are not in it. Never a group
    this process does not lead."""
    def kill():
        if os.name != 'nt' and os.getpgrp() == os.getpid():
            import signal
            os.killpg(os.getpid(), signal.SIGKILL)  # windows-footgun: ok — POSIX only
        os._exit(1)
    threading.Timer(ORPHAN_GRACE_SECONDS, kill).start()


class WorkerControls:
    def __init__(self, channel, route, *, cloud_sessiondb=False, social_scope=None):
        self.channel, self.route = channel, route
        self.cloud_sessiondb = cloud_sessiondb
        self.social_scope = dict(social_scope or {})
        self.social_waiter = None
        self.receipt_waiters = {}
        self.pipe_closed = False
        self.agent = None
        self.stopped = threading.Event()
        self.finish = threading.Event()
        self.clarifications = {}
        self.lock = threading.Lock()
        self.reader = threading.Thread(target=self.read, name='managed-controls', daemon=True)
        self.reader.start()

    def stop(self):
        self.stopped.set()
        if self.agent is not None:
            from agent.interrupt_compat import request_hard_interrupt
            request_hard_interrupt(self.agent)  # parity with the canonical Stop (SessionAuthority.interrupt)
        with self.lock:
            social = getattr(self, 'social_waiter', None)
            if social is not None:
                social['event'].set()
            for state in self.clarifications.values():
                state['answer'] = _INTERRUPTED
                state['event'].set()

    def read(self):
        from tools.approval import resolve_gateway_approval
        try:
            while True:
                frame = read_frame(sys.stdin.buffer)
                if frame == {'type': 'stop'}:
                    self.stop()
                    continue
                if frame == {'type': 'finish'}:
                    self.finish.set()
                    if not self.cloud_sessiondb:
                        return
                    continue
                if self.cloud_sessiondb and frame.get('type') == 'social.preview.response':
                    if (set(frame) != {'type', 'id', 'result'} or not isinstance(frame['id'], str)
                            or not isinstance(frame['result'], dict) or set(frame['result']) != {'value'}
                            or not isinstance(frame['result']['value'], str)):
                        raise ValueError('invalid_managed_social_response')
                    with self.lock:
                        pending = self.social_waiter
                        if pending is not None and pending['id'] == frame['id'] and 'answer' not in pending:
                            pending['answer'] = frame['result']['value']
                            pending['event'].set()
                    continue
                if self.cloud_sessiondb and frame.get('type') == 'sessiondb.receipt':
                    keys = set(frame)
                    if keys not in ({'type', 'id', 'result'}, {'type', 'id', 'error'}) or not isinstance(frame['id'], str):
                        raise ValueError('invalid_cloud_worker_receipt')
                    with self.lock:
                        pending = self.receipt_waiters.get(frame['id'])
                        if pending is not None and 'receipt' not in pending:
                            pending['receipt'] = frame
                            pending['event'].set()
                            result = frame.get('result')
                            if pending['finishing'] and isinstance(result, dict) and result.get('status') == 'terminal':
                                return
                    continue
                if (set(frame) != {'type', 'prompt_id', 'value'} or frame['type'] not in {'approval', 'clarify'}
                        or not isinstance(frame['prompt_id'], str) or not isinstance(frame['value'], str)
                        or len(frame['value']) > 16384):
                    raise ValueError('invalid_managed_control')
                if frame['type'] == 'approval':
                    if frame['value'] not in {'once', 'deny', 'session', 'always'}:
                        raise ValueError('invalid_managed_control')
                    resolve_gateway_approval(self.route, frame['value'], request_id=frame['prompt_id'])
                else:
                    with self.lock:
                        state = self.clarifications.get(frame['prompt_id'])
                        if state is not None:
                            state['answer'] = frame['value']
                            state['event'].set()
        except (EOFError, OSError, ValueError) as exc:
            with self.lock:
                self.pipe_closed = True
                for pending in self.receipt_waiters.values():
                    pending['event'].set()
            self.stop()
            self.finish.set()
            if not isinstance(exc, ValueError):
                _die_with_owner()

    def persist(self, method, *, session_id, execution_id, epoch, generation, sequence, operation, payload):
        from uuid import uuid4
        from agent.runtime_session_store import WorkerPersistenceError

        if not self.cloud_sessiondb or method != 'worker.persist':
            raise WorkerPersistenceError('unsupported_operation')
        request_id = uuid4().hex
        pending = {'event': threading.Event(), 'finishing': operation == 'execution.finish'}
        with self.lock:
            if self.pipe_closed:
                raise WorkerPersistenceError('cloud_worker_receipt_unavailable')
            self.receipt_waiters[request_id] = pending
        try:
            self.channel.send('sessiondb.persist', id=request_id, session_id=session_id,
                              execution_id=execution_id, epoch=epoch, generation=generation,
                              sequence=sequence, operation=operation, payload=payload)
            pending['event'].wait(30)
            receipt = pending.get('receipt', {})
            if not isinstance(receipt.get('result'), dict):
                raise WorkerPersistenceError('cloud_worker_receipt_unavailable')
            return receipt['result']
        finally:
            with self.lock:
                self.receipt_waiters.pop(request_id, None)

    def social_preview(self, method, params):
        # Named Social operations only. Actual approval and effect authority
        # remain with the signed origin-owner host; the worker never grants.
        from uuid import uuid4
        if (not self.cloud_sessiondb or set(self.social_scope) != {'session_id', 'execution_id', 'epoch', 'generation'}
                or not isinstance(params, dict)
                or not (method in ('preview.context', 'preview.read')
                        or (method == 'social.approval' and params.get('action') in ('reserve_import', 'reserve_save'))
                        or (method == 'preview.act' and params.get('action') in (
                            'pin_word', 'elements', 'import_word', 'verify_word_preview', 'save_word_draft',
                            'observe_word_draft_listing', 'verify_word_draft_readback', 'open_word_draft_listing', 'open_verified_word_draft')))):
            return ''
        if method == 'preview.context' and params:
            return ''
        if method == 'preview.read' and set(params) - {'start', 'count', 'expected_binding', 'require_live', 'refresh_binding'}:
            return ''
        if method in ('preview.act', 'social.approval'):
            keys = {'action', 'expected_binding'}
            if params['action'] != 'elements':
                keys.add('word_source' if params['action'] == 'pin_word' else 'word_input')
            if set(params) != keys or not isinstance(params['expected_binding'], dict):
                return ''
        pending = {'id': uuid4().hex, 'event': threading.Event()}
        with self.lock:
            if self.pipe_closed or self.stopped.is_set() or self.social_waiter is not None:
                return ''
            self.social_waiter = pending
        try:
            self.channel.send('social.preview.request', id=pending['id'], **self.social_scope,
                              method=method, params=params)
            pending['event'].wait(185 if method == 'social.approval' else 25)
            return '' if self.stopped.is_set() else pending.get('answer', '')
        finally:
            with self.lock:
                if self.social_waiter is pending:
                    self.social_waiter = None

    def approval(self, data):
        from tools.approval import ack_gateway_approval
        fields = {'request_id', 'command', 'description', 'allow_session', 'allow_permanent', 'smart_denied', 'edit'}
        self.channel.send('approval', data={k: v for k, v in data.items() if k in fields})
        ack_gateway_approval(self.route, data['request_id'])

    def clarify(self, questions):
        """clarify_tool's batch contract: ``callback(questions) -> {answers, outcome, notice?}``.
        One owner prompt per question, stopping at the first that is interrupted or unanswered;
        an empty answer is a skip (``None``), as on the other surfaces. A finite turn (``chat -q`` /
        ``-z``, bound by worker_turn_scope) answers headless at once: its viewer cannot answer."""
        from gateway.session_finite import finite_clarify_reply, finite_turn_required
        if finite_turn_required() is True:
            return finite_clarify_reply()
        answers = {}
        reply = {'answers': answers, 'outcome': 'submitted'}
        for entry in questions:
            answer = self._ask(entry['question'], entry['choices'], entry['multi_select'])
            if answer is _INTERRUPTED:
                reply['outcome'] = 'cancelled'
                break
            if answer is None:
                reply['outcome'] = 'timed_out'
                break
            answers[entry['qid']] = answer.strip() or None
        return reply

    def _ask(self, question, choices, multi_select):
        import uuid
        from tools.clarify_gateway import get_clarify_timeout
        timeout = get_clarify_timeout()  # the frozen worker config; <= 0 is unlimited, as on every surface
        prompt_id = uuid.uuid4().hex
        state = {'event': threading.Event(), 'answer': None}
        with self.lock:
            if self.stopped.is_set() or len(self.clarifications) >= 16:
                return _INTERRUPTED
            self.clarifications[prompt_id] = state
        try:
            self.channel.send('clarify', prompt_id=prompt_id, question=question,
                              choices=list(choices or []), multi_select=bool(multi_select))
            state['event'].wait(timeout if timeout > 0 else None)
            return state['answer']
        finally:
            with self.lock:
                self.clarifications.pop(prompt_id, None)
            self.channel.send('prompt_settled', prompt_id=prompt_id)


_OUTBOX_NAME = re.compile(r'[A-Za-z0-9_-]{1,200}')


def outbox_dir(home, execution_id):
    """execution_id is a ledger key ('admission-worker:<hex>'); ':' is not a legal Windows path
    character, so the private outbox directory is a portable spelling of the same identity."""
    # A legacy-imported admission id is arbitrary text; never let it name a path outside
    # worker-outboxes (``../`` on POSIX, ``..\\`` or drive spellings on Windows).
    name = execution_id.replace(':', '-') if isinstance(execution_id, str) else ''
    if not _OUTBOX_NAME.fullmatch(name):
        raise ValueError('invalid_execution_id')
    return Path(home) / 'worker-outboxes' / name


def discover_profile_mcp(policy):
    """The owner's MCP registry never crosses into this fresh interpreter; connect the profile's
    configured servers here, filtered to the frozen toolset selection, before tool discovery snapshots
    agent.tools. Safe mode keeps its deliberate no-MCP policy (discover_mcp_tools returns [])."""
    from tools.mcp_oauth import suppress_interactive_oauth
    from tools.mcp_tool_discovery import discover_mcp_tools
    with suppress_interactive_oauth():
        discover_mcp_tools(allowed_mcp_names=list(policy.toolsets))


def retire_agent(agent):
    """A settled admission is a turn boundary, not the end of the session: the owner's
    in-process agent keeps its background processes, sandbox and browser between turns
    (release_clients), so the worker must too. Only memory extraction is turn-final work."""
    # A boundary task queued this turn (LLM-bound extraction) would be cancelled by the
    # provider shutdown's short drain; give it the same bounded head start cli_shutdown does.
    manager = getattr(agent, '_memory_manager', None)
    if manager is not None:
        manager.flush_pending(timeout=10)
    messages = getattr(agent, '_session_messages', None)
    agent.shutdown_memory_provider(messages if isinstance(messages, list) else None)
    agent.release_clients()


def tool_frame(call_id, name, args, *result):
    """The callback arguments an in-process turn publishes from (executor-redacted display args,
    the result and its failure verdict); the owner builds the shared tool event from them."""
    frame = {'tool_call_id': str(call_id or ''), 'name': str(name or 'tool'), 'args': args if isinstance(args, dict) else {}}
    if result:
        from agent.display import _detect_tool_failure
        frame['result'] = result[0] if isinstance(result[0], str) else str(result[0])
        frame['is_error'] = bool(_detect_tool_failure(frame['name'], result[0])[0])
    from gateway.session_tool_events import bounded_args, bounded_result
    frame['args'] = bounded_args(frame['args'])
    if result:
        frame['result'] = bounded_result(result[0], frame['is_error'])
    return json.loads(json.dumps(frame, default=str))


class CloudWorkerNotStarted(RuntimeError):
    """The profile could not launch this assignment before the worker opened its store."""


def execute(frame, channel):
    # The owner RPC below imports gateway/config modules (hermes_cli.config, providers,
    # hermes_cli.plugins) transitively; the policy must already be frozen when they load.
    cloud_sessiondb = frame.get('sessiondb_transport') == 'cloud-owner'
    if cloud_sessiondb:
        from agent.runtime_session_store import bind_worker_process
        from gateway.cloud_worker_launch import prepare_cloud_worker_launch
        bind_worker_process()
        try:
            frame = prepare_cloud_worker_launch(frame)
            bind_worker_policy(frame)
        except Exception as exc:
            raise CloudWorkerNotStarted from exc
    else:
        bind_worker_policy(frame)
    from agent.runtime_session_store import RuntimeSessionStore, WorkerRPC
    scope = dict(frame['scope'])
    controls = None
    if cloud_sessiondb:
        scope.pop('pid')  # The bootstrap authenticates the process, not the durable journal scope.
        controls = WorkerControls(channel, frame['route'], cloud_sessiondb=True, social_scope=scope)
        store = RuntimeSessionStore(controls.persist, scope, outbox_dir(frame['home'], scope['execution_id']),
                                    bind_delegation=False)
    else:
        rpc = WorkerRPC(frame['home'])
        adopted = rpc('worker.adopt', **{k: v for k, v in scope.items() if k != 'epoch'})
        if adopted['owner_epoch'] != scope['epoch']:
            raise RuntimeError('stale_epoch')
        store = RuntimeSessionStore(rpc, scope, outbox_dir(frame['home'], scope['execution_id']), adopted)
    from gateway.session_kanban import bind_worker_context
    bind_worker_context(frame)
    # Background processes a previous admission of this session started outlive that worker
    # (F24); adopt them so process_manage in this turn can poll and kill them.
    from tools.process_registry import process_registry
    process_registry.recover_from_checkpoint()
    # Store construction binds the delegation ledger before tool discovery.
    from gateway.session_policy import restore_policy, policy_scope, register_worker_hooks
    policy = restore_policy(frame['policy'])
    register_worker_hooks(policy)
    discover_profile_mcp(policy)
    from run_agent import AIAgent
    from tools.approval import register_gateway_notify, unregister_gateway_notify
    from tools.approval_context import set_current_session_key
    set_current_session_key(frame['route'])
    os.environ['HERMES_GATEWAY_SESSION'] = '1'
    from gateway.session_worker_construct import checkpoint_agent_kwargs, construct_kwargs, routing_agent_kwargs
    construct = {'ephemeral_system_prompt': policy.skills_prompt, **construct_kwargs(frame)}
    controls = controls or WorkerControls(channel, frame['route'])
    register_gateway_notify(frame['route'], controls.approval)
    agent = None
    try:
        with policy_scope(policy):
            # A Cloud execution route names the worker, not the stored conversation.
            session_key = (store.get_session(scope['session_id'])['session_key']
                           if cloud_sessiondb else frame['route'])
            agent = _construct_agent(frame, AIAgent, model=policy.model, provider=policy.provider, base_url=policy.base_url,
                api_key=frame['api_key'], session_db=store, session_id=scope['session_id'],
                enabled_toolsets=list(policy.toolsets), max_iterations=policy.max_turns,
                # A delegated child needs its own owner-registered execution, which this single-turn
                # worker cannot reserve; never offer a tool whose only outcome here is a refusal.
                disabled_toolsets=list(WORKER_DISABLED_TOOLSETS),
                reasoning_config=policy.reasoning_config,
                # ``tool`` / ``oneshot`` are storage labels for a CLI-surface agent (session_policy.SURFACES).
                platform=policy.platform if policy.source in ('tool', 'oneshot') else policy.source,
                gateway_session_key=session_key, user_id=frame['user_id'], chat_id=frame['chat_id'],
                skip_context_files=policy.ignore_rules, load_soul_identity=not policy.ignore_rules,
                skip_memory=policy.ignore_rules, skip_background_review=True, quiet_mode=True,
                pass_session_id=policy.pass_session_id,
                **checkpoint_agent_kwargs(policy.config()), **construct,
                **routing_agent_kwargs(policy.config(), policy.model, policy.provider, policy.base_url),
                stream_delta_callback=lambda text: channel.send('delta', text=text) if text else None,
                clarify_callback=controls.clarify,
                tool_start_callback=lambda call_id, name, args: channel.send('tool.start', **tool_frame(call_id, name, args)),
                tool_complete_callback=lambda call_id, name, args, result: channel.send('tool.complete',
                                                                                         **tool_frame(call_id, name, args, result)))
            if cloud_sessiondb:
                import hashlib
                agent._semantier_cloud_revision = frame['cloud_revision']
                from agent.managed_social_preview import wire_managed_social_draft
                wire_managed_social_draft(agent, controls, scope, store if frame.get('social_draft_qualification') is True else None)
                agent._semantier_cloud_turn_request = {
                    'durable_request_id': frame['request_identity'],
                    'durable_request_hash': hashlib.sha256(frame['text'].encode('utf-8')).hexdigest(),
                }
            controls.agent = agent
            if controls.stopped.is_set():
                from agent.interrupt_compat import request_hard_interrupt
                request_hard_interrupt(agent)
            channel.send('ready', pid=os.getpid())
            history = store.get_messages_as_conversation(scope['session_id'])
            from gateway.session_kanban import run_worker_turns
            if 'attachments_v1' in frame:
                from gateway.session_ingress_media import restore_attachments
                from agent.image_routing import build_native_content_parts
                media = restore_attachments(frame)
                content, skipped = build_native_content_parts(frame['text'], media['media_urls'])
                if skipped:
                    raise ValueError('managed_attachment_unavailable')
                frame = {**frame, 'text': content}
            before = (getattr(agent, 'session_prompt_tokens', 0) or 0,
                      getattr(agent, 'session_completion_tokens', 0) or 0)
            result = run_worker_turns(agent, frame, history)
            result['_turn_input_tokens'] = max(0, (getattr(agent, 'session_prompt_tokens', 0) or 0) - before[0])
            result['_turn_output_tokens'] = max(0, (getattr(agent, 'session_completion_tokens', 0) or 0) - before[1])
            retire_agent(agent)
            agent = None
            # The auto-title thread bills through this store from a daemon thread; a title landing
            # after execution.finish is a stale_generation write that fails the close-time flush.
            from agent.title_generator import wait_for_title_upgrades
            wait_for_title_upgrades()
            store.flush_token_counts()
            if result.get('final_response') is None and (result.get('interrupted') or result.get('failed')):
                result['final_response'] = ''
            channel.send('result', result=result_frame(result))
            if not controls.finish.wait(30):
                raise ValueError('managed_finish_timeout')
            if (cloud_sessiondb and not any(result.get(key) for key in ('failed', 'interrupted', 'error'))
                    and isinstance(result.get('final_response'), str) and result['final_response'].strip()):
                store.finish({
                    'request_id': frame['request_identity'],
                    'request_hash': hashlib.sha256(frame['text'].encode('utf-8')).hexdigest(),
                    'answer_hash': hashlib.sha256(result['final_response'].encode('utf-8')).hexdigest(),
                })
            else:
                store.finish()
            channel.send('finished')
    finally:
        unregister_gateway_notify(frame['route'])
        if agent is not None:
            retire_agent(agent)
        store.close()


def _construct_agent(frame, factory, **kwargs):
    """Agent construction resolves the provider credentials; a Kanban attempt that fails here
    still books the one-shot exit mapping (quota wall 75, re-login 78) before the crash."""
    try:
        return factory(**kwargs)
    except Exception as exc:
        from gateway.session_kanban import record_start_failure
        record_start_failure(frame, exc)
        raise


def hello():
    """Identity the owner verifies before it reserves: this interpreter's pid and birth plus
    the ancestor chain it observes. Launchers (uv's venv python.exe) put the owner's Popen
    handle one or two hops above; the owner, never this process, decides whether they match."""
    import psutil
    me = psutil.Process()
    return {'pid': me.pid, 'birth': me.create_time(), 'ancestors': [p.pid for p in me.parents()[:3]]}


def main():
    channel = WorkerChannel(os.fdopen(os.dup(sys.stdout.fileno()), 'wb', buffering=0))  # windows-footgun: ok — binary frames
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    # This process's own stderr only, never the channel. The owner drains it into the profile's
    # private managed-worker.log, redacting each line (patterns plus this worker's launch key and
    # assignment secret) before it reaches disk; this process never opens a profile log itself.
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler(sys.stderr))
    logger.propagate = False
    try:
        channel.send('hello', **hello())
        frame = validate_bootstrap(read_frame(sys.stdin.buffer))
        execute(frame, channel)
    except CloudWorkerNotStarted:
        # The owner can retire this unstarted assignment at sequence one.
        channel.send('error', reason='cloud_worker_not_started')
        return 1
    except Exception:
        # Runtime exceptions can contain credentials; the owner gets no raw traceback.
        logger.exception('managed worker failed')
        channel.send('error', reason='managed_worker_failed')
        return 1
    finally:
        channel.stream.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
