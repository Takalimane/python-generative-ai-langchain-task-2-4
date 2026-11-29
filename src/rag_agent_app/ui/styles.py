def knowledge_studio_css() -> str:
    return """
    <style>
    :root {
      --ks-bg: #fbfbfc;
      --ks-sidebar: #f3f4f6;
      --ks-surface: #ffffff;
      --ks-text: #18212f;
      --ks-muted: #6d7788;
      --ks-border: #e5e7eb;
      --ks-accent: #5b5ce2;
      --ks-accent-soft: #eeeeff;
      --ks-green: #1f9d78;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --ks-bg: #111318;
        --ks-sidebar: #171922;
        --ks-surface: #1d2028;
        --ks-text: #edf0f6;
        --ks-muted: #a8afbd;
        --ks-border: #30343d;
        --ks-accent: #8c8cff;
        --ks-accent-soft: #29294a;
      }
    }
    html, body, [class*="css"] {
      font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    [data-testid="stAppViewContainer"] { background: var(--ks-bg); }
    [data-testid="stSidebar"] {
      background: var(--ks-sidebar);
      border-right: 1px solid var(--ks-border);
    }
    [data-testid="stMainBlockContainer"] {
      max-width: 1180px;
      padding-top: 0;
    }
    [data-testid="stChatInput"] {
      max-width: 760px;
      margin: 0 auto;
      border: 1px solid var(--ks-border);
      border-radius: 16px;
      box-shadow: 0 8px 28px rgba(23,31,44,.08);
      background: var(--ks-surface);
    }
    [data-testid="stChatMessage"] {
      max-width: 760px;
      margin-left: auto;
      margin-right: auto;
    }
    [data-testid="stHeader"] {
      background: transparent;
    }
    [data-testid="stSidebarCollapseButton"] {
      z-index: 100;
    }
    .ks-topbar {
      min-height: 64px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      border-bottom: 1px solid var(--ks-border);
      background: var(--ks-bg);
      margin: 0 -1.5rem;
      padding: 0 1.5rem;
      position: sticky;
      top: 0;
      z-index: 50;
    }
    .ks-brand {
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 750;
      color: var(--ks-text);
    }
    .ks-brand-mark {
      width: 34px;
      height: 34px;
      display: grid;
      place-items: center;
      border-radius: 10px;
      color: white;
      background: var(--ks-accent);
      box-shadow: 0 6px 16px rgba(91,92,226,.18);
    }
    .ks-status-dot {
      display: inline-block;
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--ks-green);
      margin-right: 6px;
    }
    .ks-answer-skeleton {
      max-width: 760px;
      margin: 1rem auto;
    }
    .ks-answer-skeleton span {
      display: block;
      height: 12px;
      margin: 8px 0;
      border-radius: 6px;
      background: var(--ks-border);
      animation: ks-pulse 1.2s ease-in-out infinite;
    }
    .ks-answer-skeleton span:nth-child(2) { width: 92%; }
    .ks-answer-skeleton span:nth-child(3) { width: 68%; }
    @keyframes ks-pulse {
      0%, 100% { opacity: .45; }
      50% { opacity: 1; }
    }
    .ks-tool-step {
      border-left: 3px solid var(--ks-border);
      padding: 7px 10px;
      margin: 5px 0;
      border-radius: 6px;
      background: var(--ks-surface);
      color: var(--ks-text);
      font-size: .78rem;
    }
    .ks-tool-done { border-left-color: var(--ks-green); }
    .ks-tool-failed { border-left-color: #d95c5c; }
    .ks-tool-running { border-left-color: var(--ks-accent); }
    .ks-tool-icon { margin-right: 7px; }
    .ks-tool-meta { float: right; color: var(--ks-muted); }
    .ks-tool-args, .ks-tool-result {
      margin-top: 4px;
      color: var(--ks-muted);
      overflow-wrap: anywhere;
    }
    .ks-citation {
      display: inline-block;
      margin: 0 2px;
      padding: 1px 5px;
      border-radius: 9px;
      background: var(--ks-accent-soft);
      color: var(--ks-accent);
      font-size: .78em;
      font-weight: 750;
    }
    .ks-action-copy {
      border: 1px solid var(--ks-border);
      background: var(--ks-surface);
      color: var(--ks-text);
      border-radius: 8px;
      padding: 6px 10px;
      margin: 8px 4px 8px 0;
      cursor: pointer;
    }
    .ks-not-found, .ks-error-card {
      max-width: 760px;
      border: 1px solid var(--ks-border);
      border-radius: 12px;
      background: var(--ks-surface);
      padding: 14px 16px;
      margin: 8px 0;
      color: var(--ks-text);
    }
    .ks-not-found span {
      display: block;
      margin-top: 5px;
      color: var(--ks-muted);
    }
    .ks-error-card {
      border-left: 4px solid #d95c5c;
    }
    .ks-error-card > div {
      display: flex;
      justify-content: space-between;
      gap: 8px;
    }
    .ks-error-card p { margin: 6px 0 10px; color: var(--ks-muted); }
    .ks-error-code {
      color: var(--ks-muted);
      font-size: .72rem;
      text-transform: uppercase;
    }
    .ks-composer-status {
      max-width: 760px;
      margin: 6px auto 0;
      text-align: center;
      color: var(--ks-muted);
      font-size: .72rem;
    }
    @media (max-width: 900px) {
      [data-testid="stMainBlockContainer"] {
        padding-left: 0.8rem;
        padding-right: 0.8rem;
      }
      [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap;
      }
      [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        width: 100% !important;
        flex: 1 1 100% !important;
      }
      .ks-topbar {
        margin-left: -0.8rem;
        margin-right: -0.8rem;
        padding-left: 0.8rem;
        padding-right: 0.8rem;
      }
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after {
        animation-duration: 0.001ms !important;
        transition-duration: 0.001ms !important;
      }
    }

    /* ===== Phase 4: Sources panel enhancements ===== */
    .ks-sources-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 0.75rem;
    }
    .ks-sources-header strong { font-size: 0.88rem; }
    .ks-sources-count {
      color: var(--ks-muted); background: var(--ks-accent-soft);
      border-radius: 999px; font-size: 0.72rem; padding: 3px 8px;
    }
    .ks-sources-collapse {
      background: none; border: 1px solid var(--ks-border);
      color: var(--ks-text); border-radius: 6px;
      padding: 2px 8px; font-size: 0.72rem; cursor: pointer;
    }
    .ks-sources-collapse:hover { background: var(--ks-accent-soft); }
    .ks-sources-collapsed { display: none; }

    .ks-source-group { margin-bottom: 10px; }
    .ks-source-group-label {
      font-size: 0.7rem; font-weight: 800; letter-spacing: 0.05em;
      text-transform: uppercase; color: var(--ks-muted); margin-bottom: 5px;
    }
    .ks-source-card {
      border: 1px solid var(--ks-border); background: var(--ks-surface);
      border-radius: 10px; padding: 9px 10px; margin-bottom: 7px;
      box-shadow: 0 2px 8px rgba(23,31,44,.02);
    }
    .ks-source-card.cited { border-color: var(--ks-accent); background: var(--ks-accent-soft); }
    .ks-source-row { display: flex; align-items: flex-start; gap: 8px; }
    .ks-source-badge {
      width: 22px; height: 22px; border-radius: 6px;
      background: var(--ks-accent-soft); color: var(--ks-accent);
      display: inline-grid; place-items: center;
      font-size: 0.72rem; font-weight: 800; flex-shrink: 0;
    }
    .ks-source-info { flex: 1; min-width: 0; }
    .ks-source-name {
      font-size: 0.78rem; font-weight: 720;
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
      display: block;
    }
    .ks-source-loc { color: var(--ks-muted); font-size: 0.7rem; margin-top: 1px; }
    .ks-relevance {
      height: 5px; border-radius: 3px; background: #e8ebf0;
      margin-top: 6px; overflow: hidden;
    }
    .ks-relevance-fill { height: 100%; background: var(--ks-accent); }
    .ks-source-excerpt {
      color: var(--ks-muted); font-size: 0.74rem; line-height: 1.5;
      margin-top: 7px;
    }
    .ks-source-details summary {
      cursor: pointer; color: var(--ks-accent);
      font-size: 0.7rem; list-style: none;
    }
    .ks-source-details summary::-webkit-details-marker { display: none; }
    .ks-source-details summary::after { content: " ▸"; }
    .ks-source-details[open] summary::after { content: " ▾"; }
    .ks-source-excerpt-body {
      margin-top: 6px; display: -webkit-box;
      -webkit-line-clamp: 4; -webkit-box-orient: vertical; overflow: hidden;
    }
    .ks-source-details[open] .ks-source-excerpt-body {
      display: block; -webkit-line-clamp: unset;
    }
    .ks-source-actions { margin-top: 6px; display: flex; gap: 6px; }
    .ks-btn-copy-excerpt {
      background: none; border: 1px solid var(--ks-border);
      color: var(--ks-text); border-radius: 6px;
      padding: 3px 8px; font-size: 0.7rem; cursor: pointer;
    }
    .ks-btn-copy-excerpt:hover { background: var(--ks-accent-soft); }

    .ks-empty-sources {
      border: 1px dashed var(--ks-border); border-radius: 12px;
      padding: 26px 14px; text-align: center;
      color: var(--ks-muted); font-size: 0.78rem;
    }

    /* ===== Phase 4: Settings dialog ===== */
    .ks-settings-section { margin-bottom: 1rem; }
    .ks-settings-section strong {
      display: block; font-size: 0.8rem; font-weight: 800;
      margin-bottom: 0.5rem; color: var(--ks-text);
    }
    .ks-status-chip {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 4px 10px; border-radius: 999px; font-size: 0.72rem;
      font-weight: 700; border: 1px solid var(--ks-border);
    }
    .ks-status-notset { background: #f0f1f3; color: var(--ks-muted); border-color: var(--ks-border); }
    .ks-status-set { background: #fff7e6; color: #b26a00; border-color: #e3c98a; }
    .ks-status-verified { background: #e7f4ee; color: #1f9d78; border-color: #a3d9bd; }
    .ks-status-rejected { background: #fbeaea; color: #d95c5c; border-color: #d9a8a8; }
    .ks-status-dot-mini {
      width: 7px; height: 7px; border-radius: 50%; display: inline-block;
    }
    .ks-free-help {
      border: 1px solid var(--ks-border); border-radius: 8px;
      background: var(--ks-accent-soft); padding: 8px 10px;
      margin-top: 0.75rem; font-size: 0.72rem; color: var(--ks-text);
    }
    .ks-free-help strong { color: var(--ks-accent); }

    .ks-dialog-spinner { display: inline-block; width: 14px; height: 14px;
      border: 2px solid var(--ks-border); border-top-color: var(--ks-accent);
      border-radius: 50%; animation: ks-spin 0.8s linear infinite; }
    @keyframes ks-spin { to { transform: rotate(360deg); } }

    /* ===== Phase 4: Onboarding ===== */
    .ks-onboarding {
      border: 1px solid var(--ks-border); border-radius: 12px;
      background: var(--ks-surface); padding: 16px; margin: 12px 0;
      max-width: 720px;
    }
    .ks-onboarding strong { display: block; font-size: 0.85rem; margin-bottom: 10px; }
    .ks-onboarding-steps { display: flex; gap: 10px; margin-bottom: 10px; }
    .ks-onboarding-step {
      flex: 1; display: flex; align-items: center; gap: 8px;
      padding: 8px 10px; border-radius: 8px; border: 1px solid var(--ks-border);
      background: #f7f8fa; font-size: 0.78rem; color: var(--ks-muted);
    }
    .ks-onboarding-step.done {
      border-color: var(--ks-green); background: #eef6f2; color: #1f9d78;
    }
    .ks-onboarding-step .ks-step-dot {
      width: 16px; height: 16px; border-radius: 50%;
      border: 2px solid var(--ks-muted); display: grid; place-items: center;
      font-size: 0.7rem; font-weight: 800; flex-shrink: 0;
    }
    .ks-onboarding-step.done .ks-step-dot {
      border-color: var(--ks-green); background: var(--ks-green); color: white;
    }
    .ks-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
    .ks-chip {
      border: 1px solid var(--ks-border); border-radius: 20px;
      padding: 5px 12px; font-size: 0.74rem; color: var(--ks-text);
      background: var(--ks-surface); cursor: pointer;
    }
    .ks-chip:hover { border-color: var(--ks-accent); color: var(--ks-accent); }

    /* ===== Phase 4: States ===== */
    .ks-composer-disabled {
      opacity: 0.7; pointer-events: none; background: #f0f1f3;
    }
    .ks-indexing-progress { margin: 8px 0; font-size: 0.72rem; color: var(--ks-muted); }
    .ks-warning-chip {
      display: inline-flex; align-items: center; gap: 6px;
      border: 1px solid #e3c98a; background: #fff7e6; color: #b26a00;
      border-radius: 20px; padding: 4px 10px; font-size: 0.72rem;
      margin: 6px 0;
    }

    /* ===== Phase 4: Breakpoints ===== */
    @media (max-width: 1024px) {
      [data-testid="stMainBlockContainer"] { max-width: 100%; padding-left: 1rem; padding-right: 1rem; }
      .ks-topbar { margin-left: -1rem; margin-right: -1rem; padding-left: 1rem; padding-right: 1rem; }
    }
    @media (max-width: 768px) {
      [data-testid="stMainBlockContainer"] { padding-left: 0.75rem; padding-right: 0.75rem; }
      [data-testid="stColumn"] { width: 100% !important; flex: 1 1 100% !important; }
      [data-testid="stHorizontalBlock"] { flex-direction: column; gap: 0.5rem; }
      .source-panel { display: none !important; }
      .ks-sources-mobile { display: block !important; }
      .ks-topbar { margin-left: -0.75rem; margin-right: -0.75rem; padding-left: 0.75rem; padding-right: 0.75rem; }
    }
    @media (max-width: 390px) {
      [data-testid="stMainBlockContainer"] { padding-left: 0.5rem; padding-right: 0.5rem; }
      .ks-topbar { min-height: 56px; padding: 0 0.5rem; }
      .ks-onboarding { padding: 12px; }
    }
    @media (min-width: 769px) {
      .ks-sources-mobile { display: none !important; }
    }
    </style>
    """
