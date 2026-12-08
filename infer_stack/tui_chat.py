"""Lazy-mounted, in-memory chat tab for InferStackTUI."""
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, cast

from rich.markdown import Markdown
from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Button, Collapsible, Input, Select, Static, TabbedContent, TextArea

from .chat import ChatSession, ChatTurn, route_metadata, stream_chat

if TYPE_CHECKING:
    from .tui import InferStackTUI


class ChatInput(TextArea):
    # Modified Enter is not distinguishable from Enter in legacy terminals.
    # Keep a distinct control key and a function-key fallback.
    BINDINGS = [Binding('ctrl+s,f2,ctrl+enter', 'submit_chat', 'Send message', show=False)]

    class Submit(Message):
        pass

    def action_submit_chat(self) -> None:
        self.post_message(self.Submit())


class ChatTurnView(Vertical):
    DEFAULT_CSS = '''
    ChatTurnView { height: auto; padding: 0 1 1 1; border-bottom: solid $panel; }
    ChatTurnView Static { height: auto; }
    ChatTurnView Collapsible { height: auto; margin: 0; }
    ChatTurnView .chat-user { color: $accent; }
    ChatTurnView .chat-message-header { height: 1; margin: 1 0 0 0; }
    ChatTurnView .chat-message-header Static { width: 1fr; }
    ChatTurnView .chat-message-header Button { width: 12; min-width: 0; height: 1; border: none; padding: 0; text-wrap: nowrap; }
    ChatTurnView .chat-label { color: $text-muted; }
    ChatTurnView .chat-error { color: $error; }
    '''

    def __init__(self, turn: ChatTurn):
        super().__init__()
        self.turn = turn
        self._drawn: tuple | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(classes='chat-message-header'):
            yield Static('You', classes='chat-user', markup=False)
            yield Button('Copy prompt', classes='chat-copy-prompt')
        yield Static(self.turn.prompt, markup=False)
        with Horizontal(classes='chat-message-header'):
            yield Static('Assistant', classes='chat-label', markup=False)
            yield Button('Copy answer', classes='chat-copy-answer')
        with Collapsible(title='Reasoning (expand to view)', collapsed=True, classes='chat-reasoning'):
            yield Static('', classes='chat-thought', markup=False)
        yield Static('', classes='chat-answer', markup=False)
        yield Static('', classes='chat-error', markup=False)
        yield Static('', classes='chat-label chat-metrics', markup=False)

    def on_mount(self) -> None:
        self.draw_turn()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.has_class('chat-copy-prompt'):
            text = self.turn.prompt
        elif event.button.has_class('chat-copy-answer'):
            text = self.turn.answer
        else:
            return
        event.stop()
        app = cast('InferStackTUI', self.app)
        app._status('Copied message' if app._copy(text) else 'Clipboard unavailable')

    def draw_turn(self, context: int | None = None) -> None:
        turn = self.turn
        signature = (turn.answer, turn.reasoning, turn.status, turn.error, turn.stats(context))
        if signature == self._drawn:
            return
        old = self._drawn
        self._drawn = signature
        if old is None or signature[:3] != old[:3]:
            # Plain text during generation; render Markdown once, when done.
            self.query_one('.chat-answer', Static).update(
                Markdown(turn.answer, code_theme='monokai') if turn.status == 'complete'
                else Text(turn.answer))
            thought = self.query_one('.chat-reasoning', Collapsible)
            thought.display = bool(turn.reasoning)
            self.query_one('.chat-thought', Static).update(turn.reasoning)
        error = self.query_one('.chat-error', Static)
        error.display = bool(turn.error or turn.status == 'stopped')
        error.update((turn.error or 'Stopped by user.') + ' Partial turn not included in future requests.'
                     if error.display else '')
        self.query_one('.chat-metrics', Static).update(signature[-1])


class ChatPane(Vertical):
    """Own all chat widgets, tasks and conversation state on the UI event loop."""
    DEFAULT_CSS = '''
    ChatPane { height: 1fr; padding: 0 1; }
    ChatPane #chat-selectors, ChatPane #chat-actions { height: auto; }
    ChatPane #chat-selectors Select { width: 1fr; min-width: 10; }
    ChatPane #chat-effort { max-width: 25; }
    ChatPane #chat-limit { width: 12; }
    ChatPane #chat-actions Button { width: 1fr; min-width: 0; height: 1; border: none; text-wrap: nowrap; }
    ChatPane #chat-transcript { height: 1fr; border: solid $panel; }
    ChatPane #chat-composer { height: 5; min-height: 3; }
    ChatPane #chat-status, ChatPane #chat-help { height: auto; color: $text-muted; }
    '''

    def __init__(self, *, transport: Any = None):
        super().__init__(id='section-chat')
        self.transport = transport
        self.sessions: dict[str, ChatSession] = {}
        self.metadata: dict[str, dict] = {}
        self.models: tuple[str, ...] = ()
        self.model: str | None = None
        self.generation = None
        self.active_turn: ChatTurn | None = None
        self.active_view: ChatTurnView | None = None
        self.metadata_note = ''
        self._metadata_epoch = 0
        self._effort_options: tuple | None = None
        self._metadata_worker = None
        self._chat_mounted = False

    def compose(self) -> ComposeResult:
        with Horizontal(id='chat-selectors'):
            yield Select([], prompt='Ready chat model…', id='chat-model')
            yield Select([('Default effort', '')], value='', allow_blank=False, id='chat-effort')
            yield Input('4096', type='integer', id='chat-limit', placeholder='Max output')
            yield Button('Refresh', id='chat-refresh', tooltip='Refresh gateway reasoning/context metadata')
        yield Static('Ctrl+S / F2 sends · Enter inserts a newline · Ctrl+Enter if supported', id='chat-help', markup=False)
        yield VerticalScroll(id='chat-transcript')
        yield Static('Acquire a chat endpoint first.', id='chat-status', markup=False)
        yield ChatInput(id='chat-composer')
        with Horizontal(id='chat-actions'):
            yield Button('Send ^S', variant='primary', id='chat-send',
                         tooltip='Send message (Ctrl+S, F2, or Ctrl+Enter if supported)')
            yield Button('Stop', id='chat-stop', disabled=True)
            yield Button('Regenerate', id='chat-retry')
            yield Button('New chat', id='chat-new')
            yield Button('Copy chat', id='chat-copy')

    def on_mount(self) -> None:
        self._chat_mounted = True
        self.set_interval(0.1, self._paint_stream)
        self.sync_models(getattr(self.app, '_api_models_wanted', []))
        self._controls()

    def on_unmount(self) -> None:
        self._chat_mounted = False
        self._metadata_epoch += 1
        self.active_turn = None
        self.active_view = None
        if self.generation is not None:
            self.generation.cancel()
        if self._metadata_worker is not None:
            self._metadata_worker.cancel()

    def _client(self):
        # Import lazily: existing installations without the new optional
        # dependency can still use Dashboard and the one-shot API tester.
        try:
            import httpx
        except ImportError as ex:
            raise RuntimeError("Chat requires httpx; install infer-stack[tui].") from ex
        # Async cancellation closes the response even while waiting for tokens.
        return httpx.AsyncClient(transport=self.transport, timeout=httpx.Timeout(600, connect=15))

    def sync_models(self, names: list[str]) -> None:
        if not self._chat_mounted:
            return
        app = cast('InferStackTUI', self.app)
        models = tuple(n for n in names if app._protocol_for(n) != 'completions')
        if models == self.models:
            return
        self.models = models
        self.metadata = {n: v for n, v in self.metadata.items() if n in models}
        if self.active_turn is not None and self.model not in models:
            self.stop('Endpoint is no longer ready.')
        selector = self.query_one('#chat-model', Select)
        # Keep an unavailable selected history view until the user switches.
        options = [(n, n) for n in models]
        if self.model and self.model not in models:
            options.append((self.model + ' (not ready)', self.model))
        selector.set_options(options)
        selected = self.model or (models[0] if models else None)
        if selected is not None:
            selector.value = selected
            if selected != self.model:
                self._switch_model(selected)
        if self.app.query_one('#top', TabbedContent).active == 'tab-chat':
            self.refresh_metadata()
        self._controls()

    def refresh_metadata(self) -> None:
        if not self._chat_mounted:
            return
        if self._metadata_worker is not None:
            self._metadata_worker.cancel()
        self._metadata_epoch += 1
        if not self.models:
            self.metadata_note = ''
            return
        app = cast('InferStackTUI', self.app)
        base, key = app._litellm()
        if not base:
            self.metadata_note = 'Gateway unavailable.'
            self._controls()
            return
        self._metadata_worker = self._fetch_metadata(self._metadata_epoch, base, key)

    @work(exclusive=True, group='chat-metadata', exit_on_error=False)
    async def _fetch_metadata(self, epoch: int, base: str, key: str | None) -> None:
        try:
            # /model/info is a gateway route, not under /v1.
            url = base.rstrip('/').removesuffix('/v1') + '/model/info'
            async with self._client() as client:
                response = await client.get(url, headers={'Authorization': f'Bearer {key}'} if key else {}, timeout=15)
                response.raise_for_status()
                metadata = route_metadata(response.json())
            if epoch == self._metadata_epoch:
                self.metadata = {n: v for n, v in metadata.items() if n in self.models}
                self.metadata_note = ''
        except Exception:
            if epoch == self._metadata_epoch:
                self.metadata_note = 'Gateway metadata unavailable; using catalog efforts.'
        finally:
            if epoch == self._metadata_epoch and self._chat_mounted:
                self._controls()

    def _session(self) -> ChatSession | None:
        return self.sessions.setdefault(self.model, ChatSession()) if self.model else None

    def _context_limit(self) -> int | None:
        # MessagePump._context is Textual's message-loop context manager.
        # Do not shadow it: a failure before _pre_process leaves mount waiting.
        return self.metadata.get(self.model, {}).get('context')

    def _efforts(self) -> tuple[str, ...]:
        if self.model in self.metadata:
            return self.metadata[self.model]['efforts']
        app = cast('InferStackTUI', self.app)
        ep = app.catalog.endpoints.get(self.model) if self.model is not None else None
        return tuple(getattr(ep, 'reasoning_efforts', ()) or ())

    def _switch_model(self, model: str) -> None:
        if self.active_turn is not None or model == self.model:
            return
        old = self._session()
        composer = self.query_one('#chat-composer', ChatInput)
        if old is not None:
            old.draft = composer.text
        self.model = model
        # The model was selected above, so no optional session is needed.
        session = self.sessions.setdefault(model, ChatSession())
        composer.load_text(session.draft)
        self._render_history()
        self._controls()

    def _render_history(self) -> None:
        scroll = self.query_one('#chat-transcript', VerticalScroll)
        scroll.remove_children()
        session = self._session()
        if session and session.turns:
            scroll.mount(*(ChatTurnView(turn) for turn in session.turns))
        self.call_after_refresh(scroll.scroll_end, animate=False)

    def _controls(self) -> None:
        session = self._session()
        busy = self.active_turn is not None
        ready = self.model in self.models
        efforts = self._efforts()
        effort = self.query_one('#chat-effort', Select)
        if efforts != self._effort_options:
            self._effort_options = efforts
            effort.set_options([('Default effort', ''), *((v, v) for v in efforts)])
        if session is not None and session.effort not in efforts:
            session.effort = None
        selected = (session.effort or '') if session else ''
        if effort.value != selected:
            effort.value = selected
        effort.disabled = busy or not ready or not efforts
        self.query_one('#chat-model', Select).disabled = busy
        self.query_one('#chat-limit', Input).disabled = busy
        # Keep focus and allow drafting the next message during generation.
        # send() still rejects overlapping requests, including keyboard sends.
        self.query_one('#chat-composer', ChatInput).disabled = not ready
        self.query_one('#chat-send', Button).disabled = busy or not ready
        self.query_one('#chat-stop', Button).disabled = not busy
        self.query_one('#chat-retry', Button).disabled = busy or not ready or not bool(session and session.turns)
        self.query_one('#chat-new', Button).disabled = busy or not bool(session and session.turns)
        self.query_one('#chat-copy', Button).disabled = not bool(session and session.turns)
        if not busy:
            if ready:
                status = 'Ready'
                context = self._context_limit()
                if context:
                    status += f' · {context:,} token context'
                if not efforts:
                    status += ' · No advertised reasoning levels'
                if self.metadata_note:
                    status += ' · ' + self.metadata_note
            else:
                status = 'Endpoint not ready. Acquire a chat endpoint in Dashboard.'
            self.query_one('#chat-status', Static).update(status)

    def on_select_changed(self, event: Select.Changed) -> None:
        if (event.select.id == 'chat-model' and isinstance(event.value, str)
                and event.value == event.select.value and event.value):
            self._switch_model(event.value)
            event.stop()
        elif event.select.id == 'chat-effort':
            session = self._session()
            if session is not None and not self.active_turn and isinstance(event.value, str):
                # Ignore stale Changed events queued by set_options.
                if event.value == event.select.value:
                    session.effort = event.value if event.value in self._efforts() else None
            event.stop()

    def on_chat_input_submit(self, event: ChatInput.Submit) -> None:
        event.stop()
        self.send()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        handlers = {'chat-send': self.send, 'chat-stop': self.stop,
                    'chat-retry': lambda: self.send(retry=True),
                    'chat-new': self.new_chat, 'chat-copy': self.copy_chat,
                    'chat-refresh': self.refresh_metadata}
        handler = handlers.get(event.button.id)
        if handler:
            event.stop()
            handler()

    def new_chat(self) -> None:
        session = self._session()
        if session is not None and self.active_turn is None:
            session.turns.clear()
            session.draft = ''
            self.query_one('#chat-composer', ChatInput).load_text('')
            self._render_history()
            self._controls()

    def copy_chat(self) -> None:
        session = self._session()
        if session:
            app = cast('InferStackTUI', self.app)
            app._status('Copied chat' if app._copy(session.transcript()) else 'Clipboard unavailable')

    def send(self, *, retry: bool = False) -> None:
        session = self._session()
        if not session or self.model not in self.models or self.active_turn is not None:
            return
        composer = self.query_one('#chat-composer', ChatInput)
        prompt = composer.text
        if (retry and not session.turns) or (not retry and not prompt.strip()):
            return
        try:
            max_tokens = int(self.query_one('#chat-limit', Input).value)
            if max_tokens <= 0:
                raise ValueError
        except ValueError:
            self.query_one('#chat-status', Static).update('Max output tokens must be a positive integer.')
            return
        app = cast('InferStackTUI', self.app)
        base, key = app._litellm()
        if not base:
            self.query_one('#chat-status', Static).update('No LiteLLM gateway.')
            return
        turn = session.start(prompt, retry=retry)
        if not retry:
            composer.load_text('')
            session.draft = ''
        self.active_turn = turn
        self.active_view = ChatTurnView(turn)
        scroll = self.query_one('#chat-transcript', VerticalScroll)
        if retry:
            views = list(scroll.query(ChatTurnView))
            if views:
                views[-1].remove()
        scroll.mount(self.active_view)
        self.call_after_refresh(scroll.scroll_end, animate=False)
        self._controls()
        self.generation = self._generate(self.model, base, key, session.messages(), turn, max_tokens)

    @work(group='chat-generation', exit_on_error=False)
    async def _generate(self, model: str, base: str, key: str | None,
                        messages: list[dict], turn: ChatTurn, max_tokens: int) -> None:
        try:
            async with self._client() as client:
                await stream_chat(client, base, key, model, messages, turn, max_tokens=max_tokens)
            turn.finish('complete')
        except asyncio.CancelledError:
            if turn.status == 'streaming':
                turn.finish('stopped')
            raise
        except Exception as ex:
            turn.finish('error', str(ex).replace(key, '[redacted]')[:500] if key else str(ex)[:500])
        finally:
            if self.active_turn is turn:
                if self._chat_mounted:
                    self._paint_stream()
                self.active_turn = None
                self.active_view = None
                self.generation = None
                if self._chat_mounted:
                    self._controls()

    def stop(self, reason: str = '') -> None:
        # Invalidate ownership immediately, including cancellation before the
        # worker starts. Late cleanup can never modify a replacement turn.
        turn = self.active_turn
        if turn is None:
            return
        turn.finish('stopped', reason)
        if self.generation is not None:
            self.generation.cancel()
        self._paint_stream()
        self.active_turn = None
        self.active_view = None
        self.generation = None
        self._controls()

    def _paint_stream(self) -> None:
        if self.active_turn is None or self.active_view is None or not self.active_view.is_mounted:
            return
        scroll = self.query_one('#chat-transcript', VerticalScroll)
        follow = scroll.scroll_y >= scroll.max_scroll_y - 2
        self.active_view.draw_turn(self._context_limit())
        self.query_one('#chat-status', Static).update(self.active_turn.stats(self._context_limit()))
        if follow:
            self.call_after_refresh(scroll.scroll_end, animate=False)
