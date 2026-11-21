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
    </style>
    """
