"""Unit tests for tag-aware Danbooru / Anima prompt operations."""

from xcn_every_prompt.prompt_ops import (
    apply_rules,
    assemble_prompt,
    format_tag_for_insert,
    merge_llm_result,
    split_top_level_tags,
    strip_thinking_tags,
)


def test_whole_tag_exclude_never_corrupts_uncensored():
    raw = "1girl, breasts, uncensored, censored, bar censor, choker"
    rules = [
        {"find": "censored", "replace": "", "mode": "exclude_tag", "enabled": True},
        {"find": "bar censor", "replace": "", "mode": "exclude_tag", "enabled": True},
    ]
    out = apply_rules(raw, rules, deduplicate=True)
    assert "uncensored" in out
    assert ", un," not in out
    assert "bar censor" not in out
    # Ensure exact 'censored' token was removed while 'uncensored' survived
    tokens = [t.strip() for t in split_top_level_tags(out)]
    assert "uncensored" in tokens
    assert "censored" not in tokens


def test_whole_tag_replace_preserves_weights_and_anima_scheduling():
    raw = (
        "(small breasts:1.1), flat chest, 1girl, hatsune \\(summer\\),\n"
        "[(@jima:0.8), (@kedama milk:0.9), :@omone hokoma agm, (@rhasta:0.5), :12][:(@aki99:0.4), :8]"
    )
    rules = [
        {"find": "small breasts", "replace": "large breasts", "mode": "replace_tag", "enabled": True},
        {"find": "flat chest", "replace": "large breasts", "mode": "replace_tag", "enabled": True},
    ]
    out = apply_rules(raw, rules, deduplicate=True)
    assert "(large breasts:1.1)" in out
    assert "[(@jima:0.8), (@kedama milk:0.9), :@omone hokoma agm, (@rhasta:0.5), :12][:(@aki99:0.4), :8]" in out
    assert "hatsune \\(summer\\)" in out


def test_natural_language_paragraph_preserved():
    nl = "A solo girl with long pink hair stands under warm golden lanterns in a cozy evening stall. Soft bokeh fills the background."
    raw = f"1girl, pink hair, 1girl\n\n{nl}"
    out = apply_rules(raw, [], deduplicate=True)
    assert nl in out
    first_line = out.splitlines()[0]
    assert first_line == "1girl, pink hair"


def test_strip_thinking_and_caption_wrappers():
    raw = "<think>Let me brainstorm some tags...</think>\n<caption>1girl, starry sky, glowing lanterns</caption>"
    assert strip_thinking_tags(raw) == "1girl, starry sky, glowing lanterns"

    fenced = "```text\n1girl, twilight\n```"
    assert strip_thinking_tags(fenced) == "1girl, twilight"


def test_assemble_and_merge_llm():
    assembled = assemble_prompt(
        prefix="large breasts, curvy",
        main="1girl, school uniform",
        suffix="@omone hokoma agm",
    )
    assert assembled == "large breasts, curvy,\n1girl, school uniform,\n@omone hokoma agm"
    assert merge_llm_result("1girl, park", "Golden sunset light washes over the scene.", "append") == (
        "1girl, park\nGolden sunset light washes over the scene."
    )
    assert format_tag_for_insert("march_7th_(honkai:_star_rail)") == "march 7th \\(honkai: star rail\\)"
    assert format_tag_for_insert("kedama_milk", is_artist=True) == "@kedama milk"
