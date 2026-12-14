
def fixed_chunking(text, size=180, overlap=40):

    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Invalid chunk configuration.")

    words = text.split()
    chunks = []

    for start in range(0, len(words), size - overlap):

        end = start + size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        if end >= len(words):
            break

    return chunks


def recursive_chunking(text, size=1100, overlap=240):

    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Invalid chunk configuration.")

    separators = [
        "\n\n",
        "\n",
        ". ",
        "; ",
        ", ",
        " ",
        ""
    ]

    def split_recursive(value, level=0):

        if len(value) <= size:
            return [value]

        separator = separators[level]

        if not separator:
            return [
                value[i:i + size]
                for i in range(0, len(value), size)
            ]

        parts = value.split(separator)
        pieces = []

        for index, part in enumerate(parts):

            if index < len(parts) - 1:
                part += separator

            if len(part) > size:
                pieces.extend(
                    split_recursive(part, level + 1)
                )

            elif part:
                pieces.append(part)

        return pieces

    pieces = split_recursive(text)

    chunks = []
    current = ""

    for piece in pieces:

        if len(current) + len(piece) <= size:

            current += piece

        else:

            if current.strip():
                chunks.append(current.strip())

            available = size - len(piece)

            carry_size = min(overlap, available)

            carry = (
                current[-carry_size:]
                if carry_size > 0
                else ""
            )

            current = carry + piece

    if current.strip():
        chunks.append(current.strip())

    return chunks


def create_strategy_chunks(pages, strategy="fixed"):

    chunks = []

    for page in pages:

        text = page.get("text", "").strip()

        if not text:
            continue

        if strategy == "fixed":

            passages = fixed_chunking(text)

        elif strategy == "recursive":

            passages = recursive_chunking(text)

        else:

            raise ValueError(
                f"Unknown chunking strategy: {strategy}"
            )

        for passage in passages:

            chunks.append({
                "chunk_id": len(chunks) + 1,
                "source": page["source"],
                "page": page.get("page"),
                "text": passage,
                "strategy": strategy
            })

    return chunks
