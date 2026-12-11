import os

# Input: the documents of one patient's record in date order (dicts with id, date, name, text — as
# module3_evidence.record_judge.documents_of and the Narrative input give them). Output: split_documents(documents)
# -> consecutive parts of the record, each a list of documents whose text adds up to at most CHUNK_CHARS characters.
# Algorithm: documents are taken in order and a new part starts when the next document would pass the limit; a single
# document longer than the limit is cut at line ends into pieces that keep its id, date and name, so a quote found in
# a piece still names the document it came from. A record that fits one part comes back as one part, which is how
# every caller in this folder decides to leave the original whole-record code path untouched.

CHUNK_CHARS = int(os.environ.get("LONG_RECORD_CHUNK_CHARS", "100000"))
_HEADER = 60  # the "## [D12] 2019-03-02 name" line a reader puts above each document


def _pieces(doc: dict, limit: int) -> list[dict]:
    pieces, lines, size = [], [], 0
    for line in doc["text"].splitlines():
        if lines and size + len(line) + 1 > limit:
            pieces.append(doc | {"text": "\n".join(lines)})
            lines, size = [], 0
        lines.append(line[:limit])  # a single line longer than a part cannot be read at all; never met in a record
        size += len(lines[-1]) + 1
    if lines:
        pieces.append(doc | {"text": "\n".join(lines)})
    return pieces


def split_documents(documents: list[dict], limit: int | None = None) -> list[list[dict]]:
    limit = limit or CHUNK_CHARS
    parts, current, size = [], [], 0
    for doc in documents:
        for piece in (_pieces(doc, limit - _HEADER) if len(doc["text"]) + _HEADER > limit else [doc]):
            cost = len(piece["text"]) + _HEADER
            if current and size + cost > limit:
                parts.append(current)
                current, size = [], 0
            current.append(piece)
            size += cost
    if current:
        parts.append(current)
    return parts
