"""IFEval strict checks (Zhou et al. 2023), ported without nltk/langdetect. Word and sentence
counts use regex approximations of the original tokenizers."""
import json
import re


def _cmp(count, relation, n):
    return count < n if relation == "less than" else count >= n


def _words(r):
    return re.findall(r"\b\w+\b", r)


def _sentences(r):
    return [s for s in re.split(r"(?<=[.!?])\s+", r.strip()) if s.strip()]


def no_comma(r, **_):
    return "," not in r


def number_words(r, relation, num_words, **_):
    return _cmp(len(_words(r)), relation, num_words)


def number_sentences(r, relation, num_sentences, **_):
    return _cmp(len(_sentences(r)), relation, num_sentences)


def forbidden_words(r, forbidden_words, **_):
    return not any(re.search(r"\b" + re.escape(w) + r"\b", r, re.I) for w in forbidden_words)


def highlighted_sections(r, num_highlights, **_):
    hl = [h for h in re.findall(r"\*[^\n\*]*\*", r) if h.strip("*").strip()]
    hl += [h for h in re.findall(r"\*\*[^\n\*]*\*\*", r) if h.removeprefix("**").removesuffix("**").strip()]
    return len(hl) >= num_highlights


def keyword_frequency(r, keyword, frequency, relation, **_):
    return _cmp(len(re.findall(re.escape(keyword), r, re.I)), relation, frequency)


def repeat_prompt(r, prompt_to_repeat, **_):
    return r.strip().lower().startswith(prompt_to_repeat.strip().lower())


def quotation(r, **_):
    r = r.strip()
    return len(r) > 1 and r[0] == '"' and r[-1] == '"'


def lowercase(r, **_):
    return r == r.lower()


def existence(r, keywords, **_):
    return all(re.search(re.escape(k), r, re.I) for k in keywords)


def title(r, **_):
    return any(t.strip("<>").strip() for t in re.findall(r"<<[^\n]+>>", r))


def letter_frequency(r, letter, let_frequency, let_relation, **_):
    return _cmp(r.lower().count(letter.lower()), let_relation, let_frequency)


def bullet_lists(r, num_bullets, **_):
    n = len(re.findall(r"^\s*\*[^\*].*$", r, re.M)) + len(re.findall(r"^\s*-.*$", r, re.M))
    return n == num_bullets


def placeholders(r, num_placeholders, **_):
    return len(re.findall(r"\[.*?\]", r)) >= num_placeholders


def number_paragraphs(r, num_paragraphs, **_):
    parts = re.split(r"\s?\*\*\*\s?", r)
    n = len(parts)
    for i, p in enumerate(parts):
        if not p.strip():
            if i in (0, len(parts) - 1):
                n -= 1
            else:
                return False
    return n == num_paragraphs


def end_checker(r, end_phrase, **_):
    return r.strip().lower().endswith(end_phrase.strip().lower())


def postscript(r, postscript_marker, **_):
    m = postscript_marker.strip().lower()
    if m == "p.p.s":
        pat = r"\s*p\.\s?p\.\s?s.*$"
    elif m == "p.s.":
        pat = r"\s*p\.\s?s\..*$"
    else:
        pat = r"\s*" + re.escape(m) + r".*$"
    return bool(re.findall(pat, r.lower(), re.M))


def uppercase(r, **_):
    return r == r.upper()


def capital_word_frequency(r, capital_frequency, capital_relation, **_):
    return _cmp(sum(w.isupper() for w in _words(r)), capital_relation, capital_frequency)


def two_responses(r, **_):
    parts = r.split("******")
    valid = []
    for i, p in enumerate(parts):
        if not p.strip():
            if i not in (0, len(parts) - 1):
                return False
        else:
            valid.append(p)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def json_format(r, **_):
    s = r.strip()
    s = re.sub(r"^```(?:json|Json|JSON)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    try:
        json.loads(s)
        return True
    except ValueError:
        return False


def multiple_sections(r, section_spliter, num_sections, **_):
    return len(re.split(r"\s?" + re.escape(section_spliter) + r"\s?\d+\s?", r)) - 1 >= num_sections


def nth_paragraph_first_word(r, num_paragraphs, nth_paragraph, first_word, **_):
    paras = re.split(r"\n\n", r)
    n = len(paras)
    for p in paras:
        if not p.strip():
            n -= 1
    if nth_paragraph > n:
        return False
    para = [p for p in paras if p.strip()][nth_paragraph - 1].strip()
    first = para.split()[0].lstrip("'\"") if para.split() else ""
    word = re.split(r"[.,?!'\"]", first)[0]
    return n == num_paragraphs and word.lower() == first_word.lower()


def constrained_response(r, **_):
    return any(o in r for o in ("My answer is yes.", "My answer is no.", "My answer is maybe."))


CHECKS = {
    "punctuation:no_comma": no_comma,
    "length_constraints:number_words": number_words,
    "length_constraints:number_sentences": number_sentences,
    "keywords:forbidden_words": forbidden_words,
    "detectable_format:number_highlighted_sections": highlighted_sections,
    "keywords:frequency": keyword_frequency,
    "combination:repeat_prompt": repeat_prompt,
    "startend:quotation": quotation,
    "change_case:english_lowercase": lowercase,
    "keywords:existence": existence,
    "detectable_format:title": title,
    "keywords:letter_frequency": letter_frequency,
    "detectable_format:number_bullet_lists": bullet_lists,
    "detectable_content:number_placeholders": placeholders,
    "length_constraints:number_paragraphs": number_paragraphs,
    "startend:end_checker": end_checker,
    "detectable_content:postscript": postscript,
    "change_case:english_capital": uppercase,
    "change_case:capital_word_frequency": capital_word_frequency,
    "combination:two_responses": two_responses,
    "detectable_format:json_format": json_format,
    "detectable_format:multiple_sections": multiple_sections,
    "length_constraints:nth_paragraph_first_word": nth_paragraph_first_word,
    "detectable_format:constrained_response": constrained_response,
}


def check(response: str, ids: list, kwargs: list) -> list[bool]:
    return [CHECKS[i](response, **{k: v for k, v in kw.items() if v is not None}) for i, kw in zip(ids, kwargs)]
