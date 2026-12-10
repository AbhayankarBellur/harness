import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';

/* --------------------------------------------------------------------------
 * Architecture Node Metadata (directly reflecting P0-P4 implementation files)
 * -------------------------------------------------------------------------- */
const NODE_DETAILS = {
  Client: {
    title: 'HTTP Client / API Caller',
    phase: 'P2–P4 Interface Boundary',
    layer: 'Layer 1 (Entrypoint Placeholder) & HTTP Caller',
    files: ['docs/P2_API_FOUNDATION.md', 'docs/P3_CONVERSATION_MANAGEMENT.md'],
    symbols: ['POST /v1/agent/run', 'POST /v1/conversations/{id}/messages', 'X-Request-ID'],
    summary:
      'Sends stateless single-turn agent requests or stateful conversation turns. Receives validated JSON containing response text, selected provider/model, routing rationale, request ID, and privacy-safe context diagnostics.',
    contract:
      'Independent of provider SDKs or Deep Agents internals; swapping local vLLM for OpenRouter requires zero client payload changes beyond optional preferences.'
  },
  FastAPI: {
    title: 'FastAPI & Error Middleware Layer',
    phase: 'P2 — API Foundation',
    layer: 'Layer 4 (HTTP Surface & Validation)',
    files: ['api/app.py', 'api/routes.py', 'api/schemas.py', 'api/errors.py', 'api/config.py'],
    symbols: [
      'create_app()',
      'AgentRunRequest',
      'SendMessageRequest',
      'api_timeout_seconds',
      '/health',
      '/health/ready'
    ],
    summary:
      'Validates incoming Pydantic payloads (422 on invalid fields), attaches X-Request-ID, isolates synchronous gateway execution via asyncio.to_thread + asyncio.wait_for, and maps domain exceptions to safe HTTP status codes (503, 504, 502, 500) without stack traces or secrets.',
    contract:
      'Health checks (/health, /health/ready) inspect initialization and model health metadata without firing generation calls.'
  },
  Service: {
    title: 'AgentAPIService & ConversationLockManager',
    phase: 'P2 + P3 + P4 Coordination',
    layer: 'Layer 4 (Orchestration Service) & Layer 8 (Turn Locking)',
    files: ['api/service.py', 'db/repository.py'],
    symbols: [
      'AgentAPIService',
      'ConversationLockManager',
      'run_agent()',
      'send_message()'
    ],
    summary:
      'Coordinates stateful turns: acquires the per-conversation lock, validates active conversation status, persists the incoming user message, invokes the two-step Gateway + ContextManager flow, and commits either the completed assistant turn or failed status.',
    contract:
      'Ensures concurrent requests to the same conversation cannot interleave sequence_number values or corrupt turn history.'
  },
  SQLiteDB: {
    title: 'SQLite Persistence + Alembic Migrations',
    phase: 'P3 — Conversation Management',
    layer: 'Layer 8 (Persistence & Integrity)',
    files: [
      'db/models.py',
      'db/session.py',
      'db/repository.py',
      'migrations/versions/0001_initial_conversations.py'
    ],
    symbols: [
      'ConversationORM',
      'MessageORM',
      'ConversationRepository',
      'UniqueConstraint("conversation_id", "sequence_number")'
    ],
    summary:
      'Stores conversations and chronologically ordered messages with foreign keys, monotonic sequence_number per conversation, and sanitized metadata JSON. Preserves earlier history when a turn fails and marks failed turns so they are excluded from future prompt assembly.',
    contract:
      'Isolated behind ConversationRepository so PostgreSQL can replace SQLite without changing API or routing logic.'
  },
  GatewayStep1: {
    title: 'Model Gateway — Step 1 (Routing Decision)',
    phase: 'P1 — Model Gateway (extended in P4)',
    layer: 'Layer 5 (Model Inference & Routing)',
    files: ['gateway/gateway.py', 'gateway/routing.py', 'gateway/registry.py'],
    symbols: [
      'ModelGateway.resolve_decision()',
      'ModelRegistry',
      'DeterministicRouter',
      'SemanticRouter',
      'HybridRouter'
    ],
    summary:
      'Selects an eligible ModelSpec before assembling history using Deterministic, Semantic (Qwen structured JSON classifier), or Hybrid routing. Enforces hard constraints (health, tool support, context window, budget) over semantic recommendations.',
    contract:
      'Exposes explicit routing rationale and GenerationBudget accounting; never silently switches to an unrequested provider.'
  },
  ContextMgr: {
    title: 'Context Manager & Token Estimator',
    phase: 'P4 — Initial Context Management',
    layer: 'Layer 3 (Context & Memory — Initial Budgeted Window)',
    files: ['context/manager.py', 'context/estimator.py'],
    symbols: [
      'ContextManager',
      'TokenEstimator',
      'ContextBudgetConfig',
      'ContextAssembly',
      'DEFAULT_DEEP_AGENTS_BUILTIN_TOOL_OVERHEAD_TOKENS = 2900'
    ],
    summary:
      'Computes effective input capacity from the selected ModelSpec (context_window minus reserved output tokens, safety margin, tool schemas, and built-in Deep Agents prompt overhead), then deterministically selects recent coherent (user, assistant) pairs in chronological order.',
    contract:
      'Excluded messages are explicitly tracked in metadata.context (never silently dropped, and raw private content is omitted from diagnostics).'
  },
  DeepAgents: {
    title: 'Deep Agents & LangGraph Runtime Adapter',
    phase: 'P0 — Agent Runtime & Observability',
    layer: 'Layer 4 (Orchestration & Planning)',
    files: [
      'runtime/deep-agents/adapter.py',
      'runtime/deep-agents/tracing.py',
      'runtime/deep-agents/tools.py'
    ],
    symbols: [
      'create_runtime_agent()',
      'execute_task()',
      'LifecycleTraceCallback',
      'ExecutionTrace',
      'AgentExecutionResult'
    ],
    summary:
      'Wraps upstream create_deep_agent(model=...) without modifying the installed library, attaches LifecycleTraceCallback to record chronological model/tool/graph events, and passes selected multi-turn history messages into LangGraph state.',
    contract:
      'Completely model-agnostic: receives any configured BaseChatModel built by Gateway adapters.'
  },
  Tools: {
    title: 'Deterministic Tool Execution',
    phase: 'P0 (validated across P1–P4)',
    layer: 'Layer 6 (Tools, Connectors & MCP — Seed Tool)',
    files: ['runtime/deep-agents/tools.py', 'runtime/deep-agents/adapter.py'],
    symbols: ['calculate_total(unit_price, quantity)', 'get_default_tools()'],
    summary:
      'Executes actual Python Decimal arithmetic instead of trusting LLM mental math, invoked only when the model emits a structured tool-call decision inside LangGraph ToolNode.',
    contract:
      'LifecycleTraceCallback distinguishes model_decision (tool_call_decision_detected) from actual Python tool execution (tool_execution_started/completed).'
  },
  Providers: {
    title: 'Model Providers (Local vLLM & OpenRouter)',
    phase: 'P0 Local vLLM + P1 Multi-Provider Adapter',
    layer: 'Layer 5 (Model Inference Backends)',
    files: ['gateway/providers.py', 'gateway/errors.py', 'runtime/deep-agents/config.py'],
    symbols: [
      'BaseModelProvider',
      'LocalVLLMProvider',
      'OpenRouterProvider',
      'classify_provider_exception()'
    ],
    summary:
      'Builds configured ChatOpenAI instances for local WSL vLLM (Qwen/Qwen2.5-1.5B-Instruct-AWQ, 4096 ctx) or OpenRouter models (openai/gpt-4.1-nano, google/gemini-2.5-flash-lite, Gemma free-tier candidates), enforcing explicit timeouts and typed error classification.',
    contract:
      'Local development defaults apply only when HARNESS_MODEL_* env vars are absent; OpenRouter keys never leak into traces, DB rows, or HTTP errors.'
  }
};

/* --------------------------------------------------------------------------
 * Mermaid Diagram Initialization + Zoom / Pan / Reset + Clickable Nodes
 * -------------------------------------------------------------------------- */
async function initArchitectureDiagram() {
  const host = document.getElementById('archDiagram');
  if (!host) return;

  mermaid.initialize({
    startOnLoad: false,
    theme: 'base',
    securityLevel: 'strict',
    flowchart: { curve: 'basis', htmlLabels: true, nodeSpacing: 36, rankSpacing: 52 },
    themeVariables: {
      fontFamily: 'Kalam, Architects Daughter, cursive',
      fontSize: '15px',
      background: '#fffef9',
      primaryColor: '#edf7f1',
      primaryBorderColor: '#167c68',
      primaryTextColor: '#252522',
      secondaryColor: '#fff6d9',
      secondaryBorderColor: '#a56b13',
      tertiaryColor: '#ecf3fa',
      tertiaryBorderColor: '#326b9a',
      lineColor: '#3a3832'
    }
  });

  await mermaid.run({ nodes: [host] });

  const svg = host.querySelector('svg');
  if (!svg) return;

  const box = document.createElement('div');
  box.className = 'diagram-viewport';
  host.replaceWith(box);
  box.appendChild(svg);

  const label = document.getElementById('zoomPct');
  const vb = svg.viewBox.baseVal;
  const width = (vb && vb.width) || parseFloat(svg.getAttribute('width')) || 1100;
  const height = (vb && vb.height) || parseFloat(svg.getAttribute('height')) || 520;
  svg.setAttribute('width', String(width));
  svg.setAttribute('height', String(height));

  let scale = 1;
  let tx = 0;
  let ty = 0;
  let dragging = false;
  let sx = 0;
  let sy = 0;
  let stx = 0;
  let sty = 0;
  let pointerMoved = false;

  const clampScale = (z) => Math.min(2.6, Math.max(0.35, z));

  const renderTransform = () => {
    svg.style.transform = `translate(${tx}px, ${ty}px) scale(${scale})`;
    if (label) label.textContent = `${Math.round(scale * 100)}%`;
  };

  const fit = () => {
    const bw = box.clientWidth;
    const bh = box.clientHeight;
    if (!bw || !bh) return;
    scale = Math.min((bw - 24) / width, (bh - 24) / height, 1.15);
    tx = (bw - width * scale) / 2;
    ty = Math.max(10, (bh - height * scale) / 2);
    renderTransform();
  };

  const zoomAt = (factor, cx = box.clientWidth / 2, cy = box.clientHeight / 2) => {
    const next = clampScale(scale * factor);
    const ratio = next / scale;
    tx = cx - (cx - tx) * ratio;
    ty = cy - (cy - ty) * ratio;
    scale = next;
    renderTransform();
  };

  document.getElementById('zoomInBtn')?.addEventListener('click', () => zoomAt(1.22));
  document.getElementById('zoomOutBtn')?.addEventListener('click', () => zoomAt(0.82));
  document.getElementById('zoomResetBtn')?.addEventListener('click', fit);

  box.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      const rect = box.getBoundingClientRect();
      zoomAt(e.deltaY < 0 ? 1.12 : 0.89, e.clientX - rect.left, e.clientY - rect.top);
    },
    { passive: false }
  );

  box.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    dragging = true;
    pointerMoved = false;
    box.classList.add('dragging');
    box.setPointerCapture(e.pointerId);
    sx = e.clientX;
    sy = e.clientY;
    stx = tx;
    sty = ty;
  });

  box.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const dx = e.clientX - sx;
    const dy = e.clientY - sy;
    if (Math.abs(dx) > 4 || Math.abs(dy) > 4) pointerMoved = true;
    tx = stx + dx;
    ty = sty + dy;
    renderTransform();
  });

  const endDrag = () => {
    dragging = false;
    box.classList.remove('dragging');
  };
  box.addEventListener('pointerup', endDrag);
  box.addEventListener('pointercancel', endDrag);

  // Bind clickable node selection on Mermaid SVG nodes without script injection
  svg.querySelectorAll('.node').forEach((nodeEl) => {
    const idAttr = nodeEl.id || '';
    const matchedKey = Object.keys(NODE_DETAILS).find((key) =>
      idAttr.includes(`-${key}-`) || idAttr.startsWith(key)
    );
    if (!matchedKey) return;
    nodeEl.setAttribute('tabindex', '0');
    nodeEl.setAttribute('role', 'button');
    nodeEl.setAttribute('aria-label', `Inspect ${NODE_DETAILS[matchedKey].title}`);
    nodeEl.addEventListener('click', () => {
      if (pointerMoved) return;
      selectInspectorNode(matchedKey);
    });
    nodeEl.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        selectInspectorNode(matchedKey);
      }
    });
  });

  new ResizeObserver(fit).observe(box);
  fit();
}

function selectInspectorNode(key) {
  const data = NODE_DETAILS[key];
  if (!data) return;

  document.querySelectorAll('.node-chip').forEach((chip) => {
    chip.classList.toggle('active', chip.dataset.node === key);
  });

  const panel = document.getElementById('nodeInspector');
  if (!panel) return;

  const filesHtml = data.files.map((f) => `<code>${f}</code>`).join(' · ');
  const symbolsHtml = data.symbols.map((s) => `<span class="pill">${s}</span>`).join('');

  panel.innerHTML = `
    <div class="node-inspector-head">
      <h3>${data.title}</h3>
      <span class="badge-tag" style="font-size:12px;color:var(--blue)">${data.phase}</span>
    </div>
    <div class="node-inspector-grid">
      <div>
        <p><strong>Conceptual Layer:</strong> ${data.layer}</p>
        <p>${data.summary}</p>
        <p><strong>Boundary Contract:</strong> ${data.contract}</p>
      </div>
      <div>
        <p><strong>Verified Repository Files:</strong><br>${filesHtml}</p>
        <p style="margin-top:10px"><strong>Key Symbols & Endpoints:</strong></p>
        <div>${symbolsHtml}</div>
      </div>
    </div>
  `;
}

function initNodeInspectorChips() {
  document.querySelectorAll('.node-chip').forEach((chip) => {
    chip.addEventListener('click', () => selectInspectorNode(chip.dataset.node));
  });
  selectInspectorNode('GatewayStep1');
}

/* --------------------------------------------------------------------------
 * 8-Layer Conceptual Filter
 * -------------------------------------------------------------------------- */
function initLayerFilters() {
  const buttons = document.querySelectorAll('.filter-btn');
  const cards = document.querySelectorAll('.layer-card');
  buttons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = btn.dataset.filter;
      buttons.forEach((b) => b.classList.toggle('active', b === btn));
      cards.forEach((card) => {
        const state = card.dataset.state;
        const show = mode === 'all' || state === mode;
        card.classList.toggle('is-hidden', !show);
      });
    });
  });
}

/* --------------------------------------------------------------------------
 * Interactive P4 Context Budget Simulator (verified P1 ModelRegistry defaults)
 * -------------------------------------------------------------------------- */
const MODEL_PRESETS = {
  'local-vllm/qwen2.5-1.5b-awq': {
    label: 'Local vLLM · Qwen2.5-1.5B-Instruct-AWQ',
    contextWindow: 4096,
    reservedOutput: 512,
    pricing: 'Self-hosted ($0.00 / 1M)',
    status: 'VERIFIED (tool calling + live context P4)'
  },
  'openrouter/gpt-4.1-nano': {
    label: 'OpenRouter · openai/gpt-4.1-nano',
    contextWindow: 1047576,
    reservedOutput: 1024,
    pricing: '$0.10 in / $0.40 out per 1M',
    status: 'VERIFIED in P1'
  },
  'openrouter/gemini-2.5-flash-lite': {
    label: 'OpenRouter · google/gemini-2.5-flash-lite',
    contextWindow: 1048576,
    reservedOutput: 1024,
    pricing: '$0.10 in / $0.40 out per 1M',
    status: 'VERIFIED in P1'
  },
  'openrouter/gemma-4-26b-a4b-free': {
    label: 'OpenRouter · google/gemma-4-26b-a4b-it:free',
    contextWindow: 262144,
    reservedOutput: 1024,
    pricing: 'Free tier (50 req/day cap)',
    status: 'UNVERIFIED (HTTP 429 during P1 probe)'
  }
};

function initContextSimulator() {
  const modelSel = document.getElementById('simModel');
  const pairsRange = document.getElementById('simPairs');
  const tokPerPairRange = document.getElementById('simPairTokens');
  const safetyRange = document.getElementById('simSafety');
  const toolSelect = document.getElementById('simTools');
  if (!modelSel || !pairsRange || !tokPerPairRange || !safetyRange || !toolSelect) return;

  const update = () => {
    const spec = MODEL_PRESETS[modelSel.value];
    const totalPairs = Number(pairsRange.value);
    const pairTokens = Number(tokPerPairRange.value);
    const safetyMargin = Number(safetyRange.value);
    const includeDeepAgentsOverhead = toolSelect.value === 'deepagents';

    document.getElementById('simPairsOut').textContent = `${totalPairs} pairs (${totalPairs * 2} msgs)`;
    document.getElementById('simPairTokensOut').textContent = `${pairTokens} tok/pair`;
    document.getElementById('simSafetyOut').textContent = `${safetyMargin} tok`;

    const reservedOutput = spec.reservedOutput;
    const effectiveInputCap = Math.max(0, spec.contextWindow - reservedOutput - safetyMargin);
    const systemAndCurrent = 128; // representative concise system + current turn prompt
    const toolOverhead = includeDeepAgentsOverhead ? 2900 + 32 : 32;
    const fixedOverhead = systemAndCurrent + toolOverhead;
    const historyBudget = Math.max(0, effectiveInputCap - fixedOverhead);

    let keptPairs = 0;
    let selectedHistoryTokens = 0;
    for (let i = 0; i < totalPairs; i++) {
      if (selectedHistoryTokens + pairTokens <= historyBudget) {
        selectedHistoryTokens += pairTokens;
        keptPairs++;
      } else {
        break;
      }
    }

    const excludedMsgs = (totalPairs - keptPairs) * 2;
    const estimatedInput = fixedOverhead + selectedHistoryTokens;
    const utilization = effectiveInputCap > 0 ? Math.min(100, (estimatedInput / effectiveInputCap) * 100) : 100;
    const statusOk = fixedOverhead <= effectiveInputCap;

    document.getElementById('mWindow').textContent = spec.contextWindow.toLocaleString();
    document.getElementById('mEffectiveCap').textContent = effectiveInputCap.toLocaleString();
    document.getElementById('mSelected').textContent = `${keptPairs * 2} / ${totalPairs * 2} msgs`;
    document.getElementById('mExcluded').textContent = `${excludedMsgs} msgs`;
    document.getElementById('mUtil').textContent = `${utilization.toFixed(1)}%`;
    document.getElementById('mStatus').textContent = statusOk ? 'WITHIN BUDGET' : 'EXCEEDS CAP';
    document.getElementById('mStatus').style.color = statusOk ? 'var(--green)' : 'var(--red)';
    document.getElementById('simSummaryNote').textContent =
      `${spec.label} · ${spec.pricing} · ${spec.status}. Selected ${keptPairs} recent coherent turn pairs (${selectedHistoryTokens.toLocaleString()} history tokens) with ${toolOverhead.toLocaleString()} tool-schema + Deep Agents overhead tokens.`;

    renderBudgetChart({
      windowTotal: spec.contextWindow,
      fixedOverhead,
      selectedHistoryTokens,
      remainingInput: Math.max(0, effectiveInputCap - estimatedInput),
      safetyMargin,
      reservedOutput
    });
  };

  [modelSel, pairsRange, tokPerPairRange, safetyRange, toolSelect].forEach((el) =>
    el.addEventListener('input', update)
  );
  update();
}

function renderBudgetChart({
  windowTotal,
  fixedOverhead,
  selectedHistoryTokens,
  remainingInput,
  safetyMargin,
  reservedOutput
}) {
  const svg = document.getElementById('budgetSvg');
  const legendEl = document.getElementById('budgetLegend');
  if (!svg) return;

  const W = 560;
  const H = 96;
  const barX = 12;
  const barW = 536;
  const barY = 38;
  const barH = 42;

  const segments = [
    { label: 'System + Tool Overhead', val: fixedOverhead, color: '#326b9a' },
    { label: 'Selected History', val: selectedHistoryTokens, color: '#167c68' },
    { label: 'Remaining Headroom', val: remainingInput, color: '#ece7d5' },
    { label: 'Safety Margin', val: safetyMargin, color: '#e9c46a' },
    { label: 'Reserved Output', val: reservedOutput, color: '#d97757' }
  ];

  // For massive 1M context windows, scale the active overhead closeup so slices stay visible
  const isHuge = windowTotal > 32768;
  const trackTotal = isHuge
    ? Math.max(10000, fixedOverhead + selectedHistoryTokens + safetyMargin + reservedOutput + 1500)
    : windowTotal;

  let cursor = barX;
  let rects = '';
  segments.forEach((seg) => {
    const frac = Math.min(1, seg.val / trackTotal);
    const w = Math.max(seg.val > 0 ? 4 : 0, frac * barW);
    const drawW = Math.min(barX + barW - cursor, w);
    if (drawW > 0) {
      rects += `<rect x="${cursor.toFixed(1)}" y="${barY}" width="${drawW.toFixed(1)}" height="${barH}" fill="${seg.color}" stroke="#333" stroke-width="1.5"/>`;
      cursor += drawW;
    }
  });

  const subtitle = isHuge
    ? `Scaled active closeup (${trackTotal.toLocaleString()} tok span inside ${windowTotal.toLocaleString()} window)`
    : `Full context window allocation (${windowTotal.toLocaleString()} tokens total)`;

  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.innerHTML = `
    <text x="12" y="22" font-family="DM Mono, monospace" font-size="11.5" fill="#65635c">${subtitle}</text>
    ${rects}
    <rect x="${barX}" y="${barY}" width="${barW}" height="${barH}" fill="none" stroke="#333" stroke-width="2" rx="4"/>
  `;

  if (legendEl) {
    legendEl.innerHTML = segments
      .map(
        (seg) =>
          `<div class="legend-item"><span class="legend-swatch" style="background:${seg.color}"></span><span>${seg.label}: <strong>${seg.val.toLocaleString()}</strong> tok</span></div>`
      )
      .join('');
  }
}

/* --------------------------------------------------------------------------
 * Copy Buttons & Floating TOC Nav
 * -------------------------------------------------------------------------- */
function initUtilities() {
  document.querySelectorAll('.copy-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const code = btn.parentElement?.querySelector('code');
      if (!code) return;
      try {
        await navigator.clipboard.writeText(code.innerText);
        btn.textContent = 'COPIED';
        setTimeout(() => {
          btn.textContent = 'COPY';
        }, 1200);
      } catch {
        btn.textContent = 'SELECT';
      }
    });
  });

  const toggle = document.getElementById('projectNavToggle');
  const menu = document.getElementById('projectNavMenu');
  if (!toggle || !menu) return;

  toggle.addEventListener('click', () => {
    const opening = menu.hidden;
    menu.hidden = !opening;
    toggle.setAttribute('aria-expanded', String(opening));
  });

  menu.querySelectorAll('a').forEach((link) => {
    link.addEventListener('click', () => {
      menu.hidden = true;
      toggle.setAttribute('aria-expanded', 'false');
    });
  });

  document.addEventListener('click', (e) => {
    if (!menu.hidden && !e.target.closest('.toc-float')) {
      menu.hidden = true;
      toggle.setAttribute('aria-expanded', 'false');
    }
  });
}

/* --------------------------------------------------------------------------
 * Bootstrap
 * -------------------------------------------------------------------------- */
document.addEventListener('DOMContentLoaded', () => {
  initLayerFilters();
  initNodeInspectorChips();
  initContextSimulator();
  initUtilities();
  initArchitectureDiagram().catch((err) => {
    console.warn('Mermaid diagram initialization fallback:', err);
  });
});
