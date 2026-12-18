from collections.abc import Callable

from transformers import PreTrainedTokenizerFast

LETTERS = "abcdefghijklmnopqrstuvwxyz"
LETTERS_UPPER = LETTERS.upper()
ALL_ALPHA_LETTERS = LETTERS + LETTERS_UPPER


def get_tokens(
    tokenizer: PreTrainedTokenizerFast,
    filter: Callable[[str], bool] = lambda _token: True,
    replace_special_chars: bool = True,
) -> list[str]:
    result = []
    # Fast tokenizers return the vocab dict in a random order each process, so sort by
    # token id; otherwise seeded shuffles of the vocab differ from run to run.
    vocab = tokenizer.get_vocab()
    for token in sorted(vocab, key=vocab.__getitem__):
        word = convert_tokens_to_string(token, tokenizer)
        if filter(word):
            result.append(word if replace_special_chars else token)
    return result


def convert_tokens_to_string(token: str, tokenizer: PreTrainedTokenizerFast) -> str:
    converted = tokenizer.convert_tokens_to_string([token])
    # special case for mistral tokenizer's broken handling of leading space tokens
    # see: https://github.com/adamkarvonen/SAEBench/issues/68#issuecomment-2794621999
    if (
        len(token) > 0
        and token[0] == "▁"
        and (len(converted) == 0 or converted[0] != " ")
    ):
        converted = " " + converted
    return converted


def get_alpha_tokens(
    tokenizer: PreTrainedTokenizerFast,
    allow_leading_space: bool = True,
    replace_special_chars: bool = True,
) -> list[str]:
    def filter_alpha(token: str) -> bool:
        if allow_leading_space and token.startswith(" "):
            token = token[1:]
        if len(token) == 0:
            return False
        return all(char in ALL_ALPHA_LETTERS for char in token)

    return get_tokens(
        tokenizer, filter_alpha, replace_special_chars=replace_special_chars
    )
