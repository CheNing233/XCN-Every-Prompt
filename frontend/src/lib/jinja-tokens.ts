/**
 * Jinja2 Composer Token builders, escaping, and capsule parser for Q-layer variables.
 */

export type JinjaTokenKind =
  | "skill"
  | "preset"
  | "wildcard"
  | "tag"
  | "msg"
  | "turn"
  | "latest"
  | "external"
  | "random_lib"
  | "pick"
  | "jinja";

export interface JinjaTokenDescriptor {
  id: string;
  index: number;
  start: number;
  end: number;
  raw: string;
  expr: string;
  kind: JinjaTokenKind;
  label: string;
  detail: string;
  arg?: string;
  isArtist?: boolean;
}

/**
 * Escape a string for safe embedding inside single-quoted Jinja2 string literals `'...'`.
 */
export function escapeJinjaStr(value: string): string {
  return String(value ?? "")
    .replace(/\\/g, "\\\\")
    .replace(/'/g, "\\'")
    .replace(/\r/g, "\\r")
    .replace(/\n/g, "\\n");
}

const UNESCAPE_MAP: Record<string, string> = {
  "\\": "\\",
  "'": "'",
  '"': '"',
  n: "\n",
  r: "\r",
  t: "\t",
};

function unescapeJinjaStr(value: string): string {
  return String(value ?? "").replace(
    /\\(\\|'|"|n|r|t)/g,
    (_, ch: string) => UNESCAPE_MAP[ch] ?? ch
  );
}

export function buildSkillToken(skillId: string): string {
  return `{{ skill('${escapeJinjaStr(skillId.trim())}') }}`;
}

export function buildPresetToken(titleOrId: string | number, useId = false): string {
  if (useId || typeof titleOrId === "number") {
    const num = Number(titleOrId);
    if (Number.isFinite(num)) {
      return `{{ preset(${num}) }}`;
    }
  }
  const s = String(titleOrId ?? "").trim();
  if (!s) return "{{ preset('') }}";
  return `{{ preset('${escapeJinjaStr(s)}') }}`;
}

export function buildWildcardToken(name: string): string {
  const clean = String(name ?? "").trim().replace(/^__+|__+$/g, "");
  return `{{ wc('${escapeJinjaStr(clean)}') }}`;
}

export function buildTagToken(name: string, artist = false): string {
  const clean = String(name ?? "").trim();
  if (artist) {
    return `{{ tag('${escapeJinjaStr(clean)}', artist=true) }}`;
  }
  return `{{ tag('${escapeJinjaStr(clean)}') }}`;
}

export function buildMsgToken(seq: number): string {
  return `{{ msg(${Math.max(1, Math.floor(Number(seq) || 1))}) }}`;
}

export function buildTurnToken(seq: number): string {
  return `{{ turn(${Math.max(1, Math.floor(Number(seq) || 1))}) }}`;
}

export function buildLatestToken(): string {
  return "{{ latest }}";
}

export function buildExternalToken(): string {
  return "{{ external }}";
}

export function buildRandomLibToken(opts?: {
  kind?: string;
  folder?: string;
  favorite?: boolean;
  query?: string;
}): string {
  const args: string[] = [];
  if (opts?.kind) args.push(`kind='${escapeJinjaStr(opts.kind)}'`);
  if (opts?.folder) args.push(`folder='${escapeJinjaStr(opts.folder)}'`);
  if (opts?.favorite) args.push("favorite=true");
  if (opts?.query) args.push(`query='${escapeJinjaStr(opts.query)}'`);
  return `{{ random_lib(${args.join(", ")}) }}`;
}

export function buildPickToken(options: string[]): string {
  const clean = options.map((o) => `'${escapeJinjaStr(o)}'`).join(", ");
  return `{{ pick(${clean}) }}`;
}

const DEFAULT_SKILL_LABELS: Record<string, string> = {
  expand_nl: "扩写 NL",
  brainstorm: "灵感",
  refine_tags: "润色",
  zh_to_prompt: "中译英",
  describe_image: "看图",
  custom: "自定义",
};

interface RawJinjaSpan {
  start: number;
  end: number;
  raw: string;
  expr: string;
}

/**
 * Scan `{{ ... }}` blocks while respecting single/double quoted string literals and `\` escapes,
 * so expressions like `{{ 'a' ~ '}}' ~ 'b' }}` are not truncated at an inner `}}`.
 */
function scanJinjaExpressions(input: string): RawJinjaSpan[] {
  const spans: RawJinjaSpan[] = [];
  let cursor = 0;
  while (cursor < input.length) {
    const open = input.indexOf("{{", cursor);
    if (open === -1) break;
    let j = open + 2;
    let quote: "'" | '"' | null = null;
    let closedAt = -1;
    while (j < input.length) {
      const ch = input[j];
      if (quote !== null) {
        if (ch === "\\") {
          j += 2;
          continue;
        }
        if (ch === quote) {
          quote = null;
        }
        j += 1;
        continue;
      }
      if (ch === "'" || ch === '"') {
        quote = ch;
        j += 1;
        continue;
      }
      if (ch === "}" && input[j + 1] === "}") {
        closedAt = j + 2;
        break;
      }
      j += 1;
    }
    if (closedAt === -1) break;
    spans.push({
      start: open,
      end: closedAt,
      raw: input.slice(open, closedAt),
      expr: input.slice(open + 2, closedAt - 2),
    });
    cursor = closedAt;
  }
  return spans;
}

function extractFirstStringArg(argsText: string): string | null {
  const single = argsText.match(/^\s*'((?:\\.|[^'\\])*)'/);
  if (single) return unescapeJinjaStr(single[1]);
  const dbl = argsText.match(/^\s*"((?:\\.|[^"\\])*)"/);
  if (dbl) return unescapeJinjaStr(dbl[1]);
  return null;
}

function classifyJinjaExpr(
  expr: string,
  skillLabels: Record<string, string> = DEFAULT_SKILL_LABELS
): Omit<JinjaTokenDescriptor, "id" | "index" | "start" | "end" | "raw" | "expr"> {
  const trimmed = expr.trim();

  // {{ skill('expand_nl') }}
  const skillMatch = trimmed.match(/^skill\s*\(([\s\S]*)\)$/);
  if (skillMatch) {
    const id = extractFirstStringArg(skillMatch[1]) ?? skillMatch[1].trim();
    const label = skillLabels[id] || id || "Skill";
    return {
      kind: "skill",
      label: `⚡ ${label}`,
      detail: `Skill: ${id}`,
      arg: id,
    };
  }

  // {{ preset('...') }} or {{ tpl('...') }} or {{ template('...') }} or {{ preset(12) }}
  const presetMatch = trimmed.match(/^(?:preset|tpl|template)\s*\(([\s\S]*)\)$/);
  if (presetMatch) {
    const rawArg = presetMatch[1].trim();
    const strArg = extractFirstStringArg(rawArg);
    const val = strArg ?? rawArg;
    return {
      kind: "preset",
      label: `📚 ${val || "预设"}`,
      detail: `词库预设: ${val}`,
      arg: val,
    };
  }

  // {{ wc('...') }} or {{ wildcard('...') }}
  const wcMatch = trimmed.match(/^(?:wc|wildcard)\s*\(([\s\S]*)\)$/);
  if (wcMatch) {
    const val = extractFirstStringArg(wcMatch[1]) ?? wcMatch[1].trim();
    return {
      kind: "wildcard",
      label: `🎲 ${val || "wc"}`,
      detail: `Wildcard: ${val}`,
      arg: val,
    };
  }

  // {{ tag('...', artist=true) }}
  const tagMatch = trimmed.match(/^tag\s*\(([\s\S]*)\)$/);
  if (tagMatch) {
    const rawArgs = tagMatch[1];
    const val = extractFirstStringArg(rawArgs) ?? rawArgs.trim();
    const isArtist = /\bartist\s*=\s*(?:true|True|1)\b/.test(rawArgs);
    return {
      kind: "tag",
      label: isArtist ? `@${val}` : `# ${val}`,
      detail: isArtist ? `画师 Tag: @${val}` : `Tag: ${val}`,
      arg: val,
      isArtist,
    };
  }

  // {{ msg(1) }}
  const msgMatch = trimmed.match(/^msg\s*\(\s*(\d+)\s*\)$/);
  if (msgMatch) {
    return {
      kind: "msg",
      label: `💬 #${msgMatch[1]}`,
      detail: `引用会话消息 #${msgMatch[1]}`,
      arg: msgMatch[1],
    };
  }

  // {{ turn(1) }}
  const turnMatch = trimmed.match(/^turn\s*\(\s*(\d+)\s*\)$/);
  if (turnMatch) {
    return {
      kind: "turn",
      label: `💬 #${turnMatch[1]}`,
      detail: `引用会话气泡 #${turnMatch[1]}`,
      arg: turnMatch[1],
    };
  }

  // {{ latest }}
  if (trimmed === "latest") {
    return {
      kind: "latest",
      label: "⚡ 最新回复",
      detail: "引用当前会话最新一条回复",
    };
  }

  // {{ external }}
  if (trimmed === "external") {
    return {
      kind: "external",
      label: "🔌 外部输入",
      detail: "引用画布 external_text 端口文本",
    };
  }

  // {{ random_lib(...) }} or {{ lib(...) }}
  const rlibMatch = trimmed.match(/^(?:random_lib|lib)\s*\(([\s\S]*)\)$/);
  if (rlibMatch) {
    const args = rlibMatch[1].trim();
    const shortArgs = args.length > 18 ? `${args.slice(0, 18)}…` : args;
    return {
      kind: "random_lib",
      label: args ? `🎰 随机库(${shortArgs})` : "🎰 随机词库",
      detail: `从提示词库随机抽取: ${trimmed}`,
      arg: args,
    };
  }

  // {{ pick(...) }}
  const pickMatch = trimmed.match(/^pick\s*\(([\s\S]*)\)$/);
  if (pickMatch) {
    const rawArgs = pickMatch[1].trim();
    const quotedOpts = Array.from(rawArgs.matchAll(/'((?:\\.|[^'\\])*)'|"((?:\\.|[^"\\])*)"/g)).map(
      (m) => unescapeJinjaStr(m[1] ?? m[2] ?? "")
    );
    const label =
      quotedOpts.length >= 2
        ? `🎯 ${quotedOpts.slice(0, 2).join(" / ")}${quotedOpts.length > 2 ? ` +${quotedOpts.length - 2}` : ""}`
        : `🎯 pick(${rawArgs.length > 18 ? `${rawArgs.slice(0, 18)}…` : rawArgs})`;
    return {
      kind: "pick",
      label,
      detail: `随机多选一: ${trimmed}`,
      arg: rawArgs,
    };
  }

  return {
    kind: "jinja",
    label: `🧩 ${trimmed.slice(0, 22)}${trimmed.length > 22 ? "…" : ""}`,
    detail: trimmed,
  };
}

/**
 * Parse every `{{ ... }}` token in `prompt` into structured capsule descriptors.
 */
export function parseJinjaTokens(
  prompt: string,
  skillLabels?: Record<string, string>
): JinjaTokenDescriptor[] {
  if (!prompt || !prompt.includes("{{")) return [];
  const mergedLabels = skillLabels
    ? { ...DEFAULT_SKILL_LABELS, ...skillLabels }
    : DEFAULT_SKILL_LABELS;
  const out: JinjaTokenDescriptor[] = [];
  const spans = scanJinjaExpressions(prompt);
  for (let idx = 0; idx < spans.length; idx += 1) {
    const span = spans[idx];
    const meta = classifyJinjaExpr(span.expr, mergedLabels);
    out.push({
      id: `jt_${idx}_${span.start}`,
      index: idx,
      start: span.start,
      end: span.end,
      raw: span.raw,
      expr: span.expr,
      ...meta,
    });
  }
  return out;
}

/**
 * Remove a specific parsed Jinja token span cleanly from `prompt`.
 */
export function removeJinjaToken(
  prompt: string,
  token: Pick<JinjaTokenDescriptor, "start" | "end">
): string {
  const before = prompt.slice(0, token.start);
  const after = prompt.slice(token.end);
  const joined =
    before.endsWith(" ") && after.startsWith(" ")
      ? before + after.slice(1)
      : before + after;
  return joined.replace(/^[ \t]+/, "").replace(/[ \t]{2,}/g, " ");
}

export interface JinjaContextMatch {
  mode: "jinja_fn" | "wc_arg" | "preset_arg" | "skill_arg";
  query: string;
  replaceStart: number;
  replaceEnd: number;
}

function findUnclosedJinjaOpen(beforeCaret: string): number {
  let cursor = 0;
  while (cursor < beforeCaret.length) {
    const open = beforeCaret.indexOf("{{", cursor);
    if (open === -1) return -1;
    let j = open + 2;
    let quote: "'" | '"' | null = null;
    let closedAt = -1;
    while (j < beforeCaret.length) {
      const ch = beforeCaret[j];
      if (quote !== null) {
        if (ch === "\\") {
          j += 2;
          continue;
        }
        if (ch === quote) {
          quote = null;
        }
        j += 1;
        continue;
      }
      if (ch === "'" || ch === '"') {
        quote = ch;
        j += 1;
        continue;
      }
      if (ch === "}" && beforeCaret[j + 1] === "}") {
        closedAt = j + 2;
        break;
      }
      j += 1;
    }
    if (closedAt === -1) {
      return open;
    }
    cursor = closedAt;
  }
  return -1;
}

function matchOpenStringArg(
  inside: string,
  fnPattern: string
): { query: string; quote: "'" | '"' } | null {
  const singleRe = new RegExp(`^\\s*${fnPattern}\\s*\\(\\s*'((?:\\\\.|[^'\\\\])*)$`);
  const single = inside.match(singleRe);
  if (single) return { query: unescapeJinjaStr(single[1]), quote: "'" };
  const dblRe = new RegExp(`^\\s*${fnPattern}\\s*\\(\\s*"((?:\\\\.|[^"\\\\])*)$`);
  const dbl = inside.match(dblRe);
  if (dbl) return { query: unescapeJinjaStr(dbl[1]), quote: '"' };
  return null;
}

function computeJinjaReplaceEnd(caret: number, afterCaret: string, quote?: "'" | '"'): number {
  if (!afterCaret) return caret;
  if (quote) {
    const tailRe =
      quote === "'"
        ? /^(?:\\.|[^'\\\n\r])*'\s*\)\s*\}\}/
        : /^(?:\\.|[^"\\\n\r])*"\s*\)\s*\}\}/;
    const m = afterCaret.match(tailRe);
    if (m) return caret + m[0].length;
    return caret;
  }
  const closeMatch = afterCaret.match(/^\s*\}\}/);
  return closeMatch ? caret + closeMatch[0].length : caret;
}

/**
 * Inspect text before caret for IDE-style Jinja2 completion inside `{{ ...`.
 * When `afterCaret` is supplied, extends `replaceEnd` past an existing closing `') }}` / `}}`.
 */
export function detectJinjaContext(beforeCaret: string, afterCaret = ""): JinjaContextMatch | null {
  const openIdx = findUnclosedJinjaOpen(beforeCaret);
  if (openIdx === -1) return null;

  const inside = beforeCaret.slice(openIdx + 2);
  const caret = beforeCaret.length;

  const wcArg = matchOpenStringArg(inside, "(?:wc|wildcard)");
  if (wcArg !== null) {
    return {
      mode: "wc_arg",
      query: wcArg.query,
      replaceStart: openIdx,
      replaceEnd: computeJinjaReplaceEnd(caret, afterCaret, wcArg.quote),
    };
  }

  const presetArg = matchOpenStringArg(inside, "(?:preset|tpl|template)");
  if (presetArg !== null) {
    return {
      mode: "preset_arg",
      query: presetArg.query,
      replaceStart: openIdx,
      replaceEnd: computeJinjaReplaceEnd(caret, afterCaret, presetArg.quote),
    };
  }

  const skillArg = matchOpenStringArg(inside, "skill");
  if (skillArg !== null) {
    return {
      mode: "skill_arg",
      query: skillArg.query,
      replaceStart: openIdx,
      replaceEnd: computeJinjaReplaceEnd(caret, afterCaret, skillArg.quote),
    };
  }

  return {
    mode: "jinja_fn",
    query: inside.trim(),
    replaceStart: openIdx,
    replaceEnd: computeJinjaReplaceEnd(caret, afterCaret),
  };
}
