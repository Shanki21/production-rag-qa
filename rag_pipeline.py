import re
import textwrap
from pathlib import Path
import os
import chromadb
import math
from collections import Counter
from dotenv import load_dotenv
from openai import OpenAI
from docx import Document
from pypdf import PdfReader
import json
from sentence_transformers import SentenceTransformer


_embedding_model = None
load_dotenv()


# All roles that our application understands.
ROLES = (
    "intern",
    "employee",
    "finance_manager",
    "legal_counsel",
    "engineering_lead",
    "hr_manager",
    "executive",
)

def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    normalized_tokens = []

    for token in tokens:
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
            token = token[:-1]

        normalized_tokens.append(token)

    return normalized_tokens

def keyword_search(
    question: str,
    user_role: str,
    top_k: int = 5,
) -> list[dict]:
    collection = get_collection()

    # Fetch text only for chunks this role is allowed to access.
    stored = collection.get(
        where={"allowed_roles": {"$contains": user_role}},
        include=["documents", "metadatas"],
    )

    ids = stored["ids"]
    documents = stored["documents"]
    metadatas = stored["metadatas"]

    if not documents:
        return []

    # Include headings so section names can help match the question.
    tokenized_docs = [
        tokenize(metadata["heading_path"] + " " + document)
        for document, metadata in zip(documents, metadatas)
    ]

    doc_lengths = [len(tokens) for tokens in tokenized_docs]
    average_length = sum(doc_lengths) / len(doc_lengths)

    # Count how many documents contain each word.
    document_frequency = Counter(
        token
        for tokens in tokenized_docs
        for token in set(tokens)
    )

    query_terms = set(tokenize(question))
    total_docs = len(tokenized_docs)
    k1 = 1.5
    b = 0.75
    matches = []

    for index, tokens in enumerate(tokenized_docs):
        term_counts = Counter(tokens)
        score = 0.0

        for term in query_terms:
            frequency = term_counts[term]

            if frequency == 0:
                continue

            doc_frequency = document_frequency[term]
            inverse_frequency = math.log(
                1 + (total_docs - doc_frequency + 0.5)
                / (doc_frequency + 0.5)
            )

            length_factor = (
                frequency + k1 * (
                    1 - b + b * doc_lengths[index] / average_length
                )
            )
            score += inverse_frequency * frequency * (k1 + 1) / length_factor

        if score > 0:
            matches.append({
                "chunk_id": ids[index],
                "content": documents[index],
                "metadata": metadatas[index],
                "bm25_score": score,
            })

    matches.sort(key=lambda match: match["bm25_score"], reverse=True)
    return matches[:top_k]

def load_sidecar_metadata(path: Path) -> dict[str, str]:
    """Read metadata from a companion file such as report.pdf.json."""
    sidecar_path = path.with_suffix(path.suffix + ".json")

    if not sidecar_path.exists():
        return {}

    metadata = json.loads(sidecar_path.read_text(encoding="utf-8"))

    if not isinstance(metadata, dict):
        raise ValueError(f"Metadata must be a JSON object: {sidecar_path}")

    return metadata    

def hybrid_search(query: str, user_role: str, top_k: int = 5) -> list[dict]:
    # Each search method returns its own ranked list of accessible chunks.
    semantic_results = semantic_search(query, user_role)
    keyword_results = keyword_search(query, user_role)

    # Keep one entry per chunk, even if both methods find it.
    combined = {}

    # Add each chunk's semantic rank to its RRF score.
    for rank, result in enumerate(semantic_results, start=1):
        chunk_id = result["chunk_id"]

        if chunk_id not in combined:
            combined[chunk_id] = result.copy()
            combined[chunk_id]["semantic_rank"] = None
            combined[chunk_id]["keyword_rank"] = None
            combined[chunk_id]["hybrid_score"] = 0.0

        combined[chunk_id]["semantic_rank"] = rank
        combined[chunk_id]["hybrid_score"] += 1 / (60 + rank)

    # Add each chunk's keyword rank to the same RRF score.
    for rank, result in enumerate(keyword_results, start=1):
        chunk_id = result["chunk_id"]

        if chunk_id not in combined:
            combined[chunk_id] = result.copy()
            combined[chunk_id]["semantic_rank"] = None
            combined[chunk_id]["keyword_rank"] = None
            combined[chunk_id]["hybrid_score"] = 0.0

        combined[chunk_id]["keyword_rank"] = rank
        combined[chunk_id]["hybrid_score"] += 1 / (60 + rank)

    # The highest combined score comes first.
    ranked_results = sorted(
        combined.values(),
        key=lambda chunk: chunk["hybrid_score"],
        reverse=True,
    )

    return ranked_results[:top_k]

def create_embedding(text: str) -> list[float]:
    global _embedding_model

    # Load the model once, then reuse it for later embeddings.
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

    vector = _embedding_model.encode(
        text,
        normalize_embeddings=True,
    )
    return vector.tolist()

def get_collection():
    client = chromadb.PersistentClient(path="chroma_db")

    return client.get_or_create_collection(
        name="company_docs"
    )

def get_collection():
    client = chromadb.PersistentClient(path="chroma_db")

    return client.get_or_create_collection(
        name="company_docs_local_384"
    )

def store_chunk(chunk: dict) -> None:
    collection = get_collection()

    # Include the heading so the embedding keeps its section context.
    text_to_embed = f"{chunk['heading_path']}\n{chunk['content']}"
    vector = create_embedding(text_to_embed)

    # upsert inserts the chunk, or updates it if this ID already exists.
    collection.upsert(
        ids=[chunk["chunk_id"]],
        documents=[chunk["content"]],
        embeddings=[vector],
        metadatas=[{
            "doc_id": chunk["doc_id"],
            "title": chunk["title"],
            "department": chunk["department"],
            "access_level": chunk["access_level"],
            "heading_path": chunk["heading_path"],
            "allowed_roles": chunk["allowed_roles"],
        }],
    )    

def index_document_folder(folder: Path) -> int:
    """Chunk and index every supported document in a folder."""
    chunks = ingest_document_folder(folder)

    for chunk in chunks:
        store_chunk(chunk)

    return len(chunks)

def semantic_search(
    question: str,
    user_role: str,
    top_k: int = 5,
) -> list[dict]:
    collection = get_collection()
    query_vector = create_embedding(question)

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where={"allowed_roles": {"$contains": user_role}},
        include=["documents", "metadatas", "distances"],
    )

    matches = []

    for index, chunk_id in enumerate(results["ids"][0]):
        matches.append({
            "chunk_id": chunk_id,
            "content": results["documents"][0][index],
            "metadata": results["metadatas"][0][index],
            "distance": results["distances"][0][index],
        })

    return matches

def roles_for_access(access_level: str, department: str) -> list[str]:
    """Return the roles allowed to read a document."""
    level = access_level.strip().lower()
    dept = department.strip().lower()

    # Public documents can be read by every role.
    if level == "public":
        return list(ROLES)

    # Employee documents are available to employees and managers,
    # but interns are excluded.
    if level == "employee":
        return [
            "employee",
            "finance_manager",
            "legal_counsel",
            "engineering_lead",
            "hr_manager",
            "executive",
        ]

    # Restricted documents are available only to the manager for that
    # department and to executives.
    if level == "restricted":
        department_manager = {
            "finance": "finance_manager",
            "legal": "legal_counsel",
            "engineering": "engineering_lead",
            "hr": "hr_manager",
        }.get(dept)

        if department_manager:
            return [department_manager, "executive"]

    # Missing or unknown access settings default to the most restrictive role.
    return ["executive"]


def load_markdown(path: Path) -> str:
    """Read a Markdown file and return its complete text."""
    return path.read_text(encoding="utf-8")

def load_document(path: Path) -> str:
    """Read text from a supported file type."""
    extension = path.suffix.lower()

    if extension in {".md", ".txt"}:
        return path.read_text(encoding="utf-8")

    if extension == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)

    if extension == ".docx":
        document = Document(str(path))
        parts = []

        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue

            style_name = paragraph.style.name
            heading_match = re.fullmatch(r"Heading (\d+)", style_name)

            if style_name == "Title":
                parts.append(f"# {text}")
            elif heading_match:
                # Keep the document title above its section headings.
                level = int(heading_match.group(1)) + 1
                parts.append(f"{'#' * level} {text}")
            else:
                parts.append(text)

        # Include table rows as text while keeping each row together.
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                parts.append(" | ".join(cells))

        return "\n\n".join(parts)

    raise ValueError(f"Unsupported document type: {extension}")

def split_by_headings(text: str) -> list[tuple[str, str]]:
    """Split Markdown text into sections and keep each section's heading path."""
    sections = []
    heading_path = []
    section_lines = []

    def save_section():
        """Save the collected text under the current heading path."""
        body = "\n".join(section_lines).strip()

        # Ignore empty sections, such as the space between two headings.
        if body:
            path = " > ".join(heading_path) or "Overview"
            sections.append((path, body))

    # Read the document one line at a time.
    for line in text.splitlines():
        # Match Markdown headings from # through ######.
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)

        if match:
            # The previous heading's text is complete; save it.
            save_section()
            section_lines.clear()

            # The number of # characters indicates the heading level.
            level = len(match.group(1))
            heading = match.group(2).strip()

            # Keep parent headings and replace headings at the current level.
            # Example: ["Policy", "Meals"] becomes ["Policy", "Receipts"]
            # when another level-two heading is found.
            heading_path[:] = heading_path[:level - 1]
            heading_path.append(heading)
        else:
            # This line belongs to the current section's content.
            section_lines.append(line)

    # Save the final section after reaching the end of the document.
    save_section()

    # If there were no headings, treat the entire document as one section.
    return sections or [("Overview", text.strip())]


def pack_section(text: str, max_chars: int = 500) -> list[str]:
    """Combine paragraphs into chunks, splitting extra-long paragraphs if needed."""
    # Blank lines separate paragraphs.
    paragraphs = [
        paragraph.strip()
        for paragraph in text.split("\n\n")
        if paragraph.strip()
    ]

    chunks = []
    current = ""

    for paragraph in paragraphs:
        # If a single paragraph is too long, split it at word boundaries.
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""

            chunks.extend(
                textwrap.wrap(
                    paragraph,
                    width=max_chars,
                    break_long_words=False,
                    break_on_hyphens=False,
                )
            )
            continue

        # Try adding this paragraph to the chunk we are currently building.
        candidate = f"{current}\n\n{paragraph}".strip()

        if current and len(candidate) > max_chars:
            # The paragraph would make the chunk too long, so start a new chunk.
            chunks.append(current)
            current = paragraph
        else:
            # The paragraph fits; keep it in the current chunk.
            current = candidate

    # Add the last chunk, if it contains text.
    if current:
        chunks.append(current)

    return chunks


def chunk_document(
    path: Path,
    max_chars: int = 500,
) -> list[dict[str, str | list[str]]]:
    text = load_document(path)

    # Markdown can provide metadata and heading sections.
    if path.suffix.lower() == ".md":
        metadata, body = parse_frontmatter(text)
        sections = split_by_headings(body)
    else:
        metadata = load_sidecar_metadata(path)

        if path.suffix.lower() == ".docx":
            sections = split_by_headings(text)
        else:
            sections = [("Overview", text.strip())]

    doc_id = metadata.get("doc_id", path.stem)
    title = metadata.get("title", path.stem)
    department = metadata.get("department", "unknown")

    # Files without declared access metadata are restricted to executives.
    access_level = metadata.get("access_level", "executive")
    allowed_roles = roles_for_access(access_level, department)

    chunks = []

    for heading_path, section_text in sections:
        for content in pack_section(section_text, max_chars):
            chunk_index = len(chunks)
            chunks.append({
                "chunk_id": f"{doc_id}:{chunk_index}",
                "doc_id": doc_id,
                "title": title,
                "department": department,
                "access_level": access_level,
                "heading_path": heading_path,
                "allowed_roles": allowed_roles,
                "content": content,
            })

    return chunks


def chunk_markdown(
    path: Path,
    max_chars: int = 500,
) -> list[dict[str, str | list[str]]]:
    """Keep the old function name working for existing calls."""
    return chunk_document(path, max_chars)


def ingest_document_folder(
    folder: Path,
) -> list[dict[str, str | list[str]]]:
    supported_types = {".md", ".txt", ".pdf", ".docx"}
    all_chunks = []

    for file_path in sorted(folder.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in supported_types:
            all_chunks.extend(chunk_document(file_path))

    return all_chunks


def ingest_markdown_folder(
    folder: Path,
) -> list[dict[str, str | list[str]]]:
    """Keep the old function name working while supporting all document types."""
    return ingest_document_folder(folder)


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse the metadata between opening and closing --- lines."""
    # If there is no opening marker, treat the whole file as document text.
    if not text.startswith("---\n"):
        return {}, text

    # Find the closing marker after the opening one.
    closing_marker = text.find("\n---", 4)

    # If the closing marker is missing, avoid treating the whole file as metadata.
    if closing_marker == -1:
        return {}, text

    metadata: dict[str, str] = {}

    # The metadata is the text between the two --- markers.
    header = text[4:closing_marker]

    for line in header.splitlines():
        # Split each line at its first colon into a key and a value.
        key, separator, value = line.partition(":")

        # Only save lines that actually contained a colon.
        if separator:
            metadata[key.strip()] = value.strip()

    # Everything after the closing marker is the document body.
    body = text[closing_marker + 4:].lstrip()

    return metadata, body
