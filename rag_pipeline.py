"""
============================================================
ISRO / NASA Mission Brief — RAG Pipeline
============================================================
Problem Statement  : Science Explainer (Problem #10)
Workshop           : Build with RAG | SISTec Gandhi Nagar
Author             : Workshop Participant
Stack              : LangChain · FAISS · HuggingFace · Anthropic
============================================================

ARCHITECTURE
------------
  Documents (PDF / TXT / Web)
       │
       ▼
  DocumentLoader  (PyPDF2 / requests / BeautifulSoup)
       │
       ▼
  TextSplitter    (RecursiveCharacterTextSplitter)
       │
       ▼
  Embeddings      (HuggingFace sentence-transformers)
       │
       ▼
  VectorStore     (FAISS — local, no server needed)
       │
       ▼
  Retriever       (similarity search → top-k chunks)
       │
       ▼
  LLM             (Anthropic Claude via langchain)
       │
       ▼
  Answer + cited source chunks → user
"""

# ─── Standard library ───────────────────────────────────────────────────────
import os
import re
import json
import textwrap
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional

# ─── Third-party ────────────────────────────────────────────────────────────
import requests
from bs4 import BeautifulSoup

# LangChain core
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQAWithSourcesChain
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# Optional: PDF support
try:
    from langchain_community.document_loaders import PyPDFLoader
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

# LLM — using Anthropic (swap for OpenAI / Ollama if preferred)
try:
    from langchain_anthropic import ChatAnthropic
    LLM_BACKEND = "anthropic"
except ImportError:
    try:
        from langchain_community.llms import Ollama   # local fallback
        LLM_BACKEND = "ollama"
    except ImportError:
        LLM_BACKEND = "none"

# Rich terminal output (optional, degrades gracefully)
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.markdown import Markdown
    from rich import print as rprint
    RICH = True
    console = Console()
except ImportError:
    RICH = False
    console = None


# ════════════════════════════════════════════════════════════════════════════
# 1.  BUILT-IN MISSION DATA  (used when no external source is available)
# ════════════════════════════════════════════════════════════════════════════

MISSION_CORPUS: List[Dict] = [
    # ── ISRO ──────────────────────────────────────────────────────────────
    {
        "source": "ISRO_Chandrayaan3",
        "title": "Chandrayaan-3 Mission",
        "agency": "ISRO",
        "content": """
Chandrayaan-3 is India's third lunar exploration mission launched by ISRO on 14 July 2023 
aboard LVM3-M4 rocket from Satish Dhawan Space Centre, Sriharikota.
Mission Objective: Demonstrate safe and soft landing on the lunar surface, rover roving on 
the Moon, and conduct in-situ scientific experiments.
Instruments: Lander (Vikram) carried RAMBHA-LP (plasma density), ChaSTE (thermal conductivity),
ILSA (seismic activity), and Laser Retroreflector Array (LRA).
Rover (Pragyan) carried APXS (Alpha Particle X-ray Spectrometer) for elemental composition 
and LIBS (Laser Induced Breakdown Spectroscope) for chemical analysis.
Outcome: On 23 August 2023 at 18:02 IST, Vikram lander successfully landed near the lunar 
south pole — making India the first country to land near the south pole and the fourth nation 
overall to achieve a soft lunar landing.
Timeline: Launch 14 July 2023 → Earth orbit → Trans-Lunar Injection → Lunar orbit → Landing 
23 August 2023. Rover operated for ~14 Earth days (one lunar day).
Scientific Findings: Pragyan confirmed the presence of sulphur, oxygen, iron, calcium, 
chromium, titanium, manganese, silicon, and aluminium near the south pole.
        """,
    },
    {
        "source": "ISRO_Mangalyaan",
        "title": "Mangalyaan (Mars Orbiter Mission)",
        "agency": "ISRO",
        "content": """
Mangalyaan, India's Mars Orbiter Mission (MOM), was launched on 5 November 2013 by ISRO using 
PSLV-C25 from Sriharikota.
Mission Objective: Demonstrate the technical capability to design, plan, and execute an 
interplanetary mission to Mars; explore Martian surface features, morphology, mineralogy, 
and Martian atmosphere.
Instruments: Lyman Alpha Photometer (LAP), Methane Sensor for Mars (MSM), Mars Exospheric 
Neutral Composition Analyser (MENCA), Mars Colour Camera (MCC), Thermal Infrared Imaging 
Spectrometer (TIS).
Outcome: MOM entered Mars orbit on 24 September 2014 in its first attempt, making India the 
first Asian nation and fourth space agency to reach Mars. Cost: ₹450 crore (~$74 million) — 
cheapest Mars mission ever.
Timeline: Launch 5 Nov 2013 → Earth orbit manoeuvres → Trans-Mars Injection Dec 2013 → 
Mars Orbit Insertion 24 Sep 2014 → Extended mission until 2022.
Scientific Findings: Detected hydrogen corona around Mars, mapped Martian surface in colour, 
measured atmospheric escape rates, and provided data on seasonal dust storms.
        """,
    },
    {
        "source": "ISRO_Aditya_L1",
        "title": "Aditya-L1 Solar Mission",
        "agency": "ISRO",
        "content": """
Aditya-L1 is India's first solar observation spacecraft launched on 2 September 2023 by ISRO 
aboard PSLV-C57 (XL variant) from Sriharikota.
Mission Objective: Study the Sun's corona, solar wind, solar flares, Coronal Mass Ejections 
(CME), and space weather from the Sun-Earth Lagrange Point 1 (L1) located ~1.5 million km 
from Earth.
Instruments: VELC (Visible Emission Line Coronagraph), SUIT (Solar Ultraviolet Imaging 
Telescope), SoLEXS (Solar Low Energy X-ray Spectrometer), HEL1OS (High Energy L1 Orbiting 
X-ray Spectrometer), ASPEX, PAPA, and MAG (magnetometer).
Outcome: Aditya-L1 was inserted into halo orbit around L1 on 6 January 2024, becoming India's 
first mission to a Lagrange point.
Timeline: Launch 2 Sep 2023 → Earth-bound manoeuvres → Trans-L1 Injection → L1 orbit insertion 
6 Jan 2024 → 5-year operational mission.
Scientific Significance: Continuous solar observation without any eclipse/occultation for 
uninterrupted space weather data.
        """,
    },
    # ── NASA ──────────────────────────────────────────────────────────────
    {
        "source": "NASA_Artemis",
        "title": "NASA Artemis Program",
        "agency": "NASA",
        "content": """
NASA's Artemis program aims to return humans to the Moon for the first time since Apollo 17 
(1972) and establish a sustainable lunar presence as a gateway to Mars.
Mission Objective: Land the first woman and first person of colour on the Moon, establish 
the Lunar Gateway orbital outpost, and develop technology for future Mars missions.
Key Missions: Artemis I (Nov 2022) — uncrewed Orion spacecraft tested SLS rocket. 
Artemis II (planned 2025) — first crewed flight around the Moon. 
Artemis III (planned 2026) — first crewed Moon landing since Apollo.
Instruments/Vehicles: Space Launch System (SLS) — most powerful rocket ever built; 
Orion Multi-Purpose Crew Vehicle; Human Landing System (SpaceX Starship variant); 
Lunar Gateway — small space station in lunar orbit.
Lunar Gateway Modules: PPE (Power and Propulsion Element), HALO (Habitation and Logistics 
Outpost), international partner modules from ESA, JAXA, CSA.
Scientific Goals: Study lunar geology at south pole (water ice deposits), test life support 
systems, grow plants in lunar gravity, and measure radiation exposure for Mars planning.
Timeline: Artemis I Nov 2022 (success) → Artemis II 2025 → Artemis III 2026 → Gateway 
assembly 2027–2030 → Mars crewed mission 2040s.
        """,
    },
    {
        "source": "NASA_James_Webb",
        "title": "James Webb Space Telescope (JWST)",
        "agency": "NASA",
        "content": """
The James Webb Space Telescope (JWST) is NASA's premier space observatory, launched on 
25 December 2021 aboard an Ariane 5 rocket from Kourou, French Guiana.
Mission Objective: Observe the universe's first galaxies formed after the Big Bang, study 
planetary atmospheres for signs of habitability, and examine star formation in dust clouds.
Instruments: NIRCam (Near-Infrared Camera), NIRSpec (Near-Infrared Spectrograph), 
MIRI (Mid-Infrared Instrument), and FGS/NIRISS (Fine Guidance Sensor / Near InfraRed 
Imager and Slitless Spectrograph).
Orbit: Halo orbit around Sun-Earth L2 point, ~1.5 million km from Earth.
Timeline: Launch 25 Dec 2021 → Mirror deployment Jan 2022 → L2 orbit Jan 2022 → 
Commissioning complete July 2022 → Science operations ongoing.
Scientific Achievements: Deepest infrared image of the universe (SMACS 0723), 
CO2 detection in exoplanet WASP-39b atmosphere, direct imaging of exoplanets, 
water vapour in protoplanetary disks, first spectra from Trappist-1 system planets.
Designed for 10+ year lifespan (fuel reserves allow 20+ years).
        """,
    },
    {
        "source": "NASA_Perseverance",
        "title": "Mars Perseverance Rover",
        "agency": "NASA",
        "content": """
NASA's Perseverance rover, part of the Mars 2020 mission, launched on 30 July 2020 and 
landed in Jezero Crater on 18 February 2021.
Mission Objective: Seek signs of ancient microbial life, collect Martian rock/soil samples 
for future return to Earth, test oxygen production on Mars, and characterise the climate.
Instruments: Mastcam-Z (stereo cameras), MEDA (weather station), MOXIE (oxygen production), 
RIMFAX (ground-penetrating radar), PIXL (X-ray lithochemistry), SHERLOC (Raman spectrometer), 
SuperCam (laser spectrometer), WATSON (close-up imager).
Companion: Ingenuity helicopter — first powered flight on another planet (April 2021); 
completed 72 flights before contact loss Jan 2024.
Outcomes: Collected 23 rock core samples cached for Mars Sample Return mission; MOXIE 
produced 122 grams of oxygen; ancient delta sediments found suggesting past habitability.
Timeline: Launch 30 Jul 2020 → Landing 18 Feb 2021 → First drive Mar 2021 → 
Ingenuity first flight 19 Apr 2021 → Ongoing surface operations.
        """,
    },
]


# ════════════════════════════════════════════════════════════════════════════
# 2.  DOCUMENT LOADER
# ════════════════════════════════════════════════════════════════════════════

class MissionDocumentLoader:
    """Loads mission documents from multiple sources."""

    def __init__(self):
        self.documents: List[Document] = []

    # ── 2a. Built-in corpus ──────────────────────────────────────────────
    def load_builtin_corpus(self) -> List[Document]:
        """Convert MISSION_CORPUS list into LangChain Documents."""
        docs = []
        for entry in MISSION_CORPUS:
            doc = Document(
                page_content=entry["content"].strip(),
                metadata={
                    "source": entry["source"],
                    "title": entry["title"],
                    "agency": entry["agency"],
                    "type": "builtin",
                },
            )
            docs.append(doc)
        print(f"[Loader] Loaded {len(docs)} built-in mission documents.")
        return docs

    # ── 2b. Plain text / markdown files ─────────────────────────────────
    def load_text_files(self, folder: str) -> List[Document]:
        """Load .txt and .md files from a folder."""
        docs = []
        folder_path = Path(folder)
        if not folder_path.exists():
            return docs
        for fp in folder_path.glob("**/*.txt"):
            text = fp.read_text(encoding="utf-8", errors="ignore")
            docs.append(Document(
                page_content=text,
                metadata={"source": str(fp), "title": fp.stem, "type": "text_file"},
            ))
        for fp in folder_path.glob("**/*.md"):
            text = fp.read_text(encoding="utf-8", errors="ignore")
            docs.append(Document(
                page_content=text,
                metadata={"source": str(fp), "title": fp.stem, "type": "markdown_file"},
            ))
        print(f"[Loader] Loaded {len(docs)} text/markdown files from {folder}.")
        return docs

    # ── 2c. PDF files ────────────────────────────────────────────────────
    def load_pdfs(self, folder: str) -> List[Document]:
        """Load PDF files using PyPDFLoader."""
        docs = []
        if not PDF_SUPPORT:
            print("[Loader] PyPDF not installed — skipping PDFs. pip install pypdf")
            return docs
        folder_path = Path(folder)
        if not folder_path.exists():
            return docs
        for fp in folder_path.glob("**/*.pdf"):
            try:
                loader = PyPDFLoader(str(fp))
                pages = loader.load()
                for page in pages:
                    page.metadata.update({"title": fp.stem, "type": "pdf"})
                docs.extend(pages)
                print(f"[Loader]   PDF loaded: {fp.name} ({len(pages)} pages)")
            except Exception as e:
                print(f"[Loader]   Warning: could not load {fp.name}: {e}")
        return docs

    # ── 2d. Web scraping ─────────────────────────────────────────────────
    def load_from_urls(self, urls: List[Tuple[str, str]]) -> List[Document]:
        """
        Scrape text from web pages.
        urls: list of (url, source_label) tuples.
        """
        docs = []
        headers = {"User-Agent": "Mozilla/5.0 (educational RAG project)"}
        for url, label in urls:
            try:
                resp = requests.get(url, headers=headers, timeout=10)
                resp.raise_for_status()
                soup = BeautifulSoup(resp.text, "html.parser")
                # Remove nav/footer noise
                for tag in soup(["script", "style", "nav", "footer", "header"]):
                    tag.decompose()
                text = soup.get_text(separator=" ", strip=True)
                # Limit to 5000 chars to keep chunks reasonable
                text = text[:5000]
                docs.append(Document(
                    page_content=text,
                    metadata={"source": label, "url": url, "type": "web"},
                ))
                print(f"[Loader]   Web page loaded: {label}")
            except Exception as e:
                print(f"[Loader]   Warning: could not scrape {url}: {e}")
        return docs

    # ── Master loader ────────────────────────────────────────────────────
    def load_all(
        self,
        data_folder: str = "mission_docs",
        urls: Optional[List[Tuple[str, str]]] = None,
    ) -> List[Document]:
        """Load from all available sources."""
        self.documents = self.load_builtin_corpus()
        self.documents += self.load_text_files(data_folder)
        self.documents += self.load_pdfs(data_folder)
        if urls:
            self.documents += self.load_from_urls(urls)
        print(f"[Loader] Total documents loaded: {len(self.documents)}")
        return self.documents


# ════════════════════════════════════════════════════════════════════════════
# 3.  TEXT SPLITTER
# ════════════════════════════════════════════════════════════════════════════

class MissionTextSplitter:
    """
    Splits documents into overlapping chunks for embedding.
    chunk_size=600, overlap=120 — good for mission reports.
    """

    def __init__(self, chunk_size: int = 600, chunk_overlap: int = 120):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
            length_function=len,
        )

    def split(self, documents: List[Document]) -> List[Document]:
        chunks = self.splitter.split_documents(documents)
        # Attach chunk index to metadata for citation
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
        print(f"[Splitter] {len(documents)} docs → {len(chunks)} chunks")
        return chunks


# ════════════════════════════════════════════════════════════════════════════
# 4.  EMBEDDINGS & VECTOR STORE
# ════════════════════════════════════════════════════════════════════════════

class MissionVectorStore:
    """
    Embeds chunks with HuggingFace sentence-transformers
    and stores them in a local FAISS index.
    Model: all-MiniLM-L6-v2  (fast, ~80 MB, great quality)
    """

    EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    INDEX_PATH  = "mission_faiss_index"

    def __init__(self):
        print(f"[VectorStore] Loading embedding model: {self.EMBED_MODEL}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.EMBED_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.db: Optional[FAISS] = None

    def build(self, chunks: List[Document]) -> FAISS:
        """Build FAISS index from chunks."""
        print(f"[VectorStore] Embedding {len(chunks)} chunks…")
        self.db = FAISS.from_documents(chunks, self.embeddings)
        print("[VectorStore] FAISS index built.")
        return self.db

    def save(self, path: str = INDEX_PATH):
        """Persist index to disk."""
        if self.db:
            self.db.save_local(path)
            print(f"[VectorStore] Index saved → {path}/")

    def load(self, path: str = INDEX_PATH) -> FAISS:
        """Load a persisted index."""
        self.db = FAISS.load_local(
            path, self.embeddings, allow_dangerous_deserialization=True
        )
        print(f"[VectorStore] Index loaded from {path}/")
        return self.db

    def get_retriever(self, k: int = 4):
        """Return a retriever for top-k similar chunks."""
        if not self.db:
            raise ValueError("Vector store not built. Call build() first.")
        return self.db.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )

    def similarity_search_with_score(self, query: str, k: int = 4):
        """Return (Document, score) pairs for a query."""
        if not self.db:
            raise ValueError("Vector store not built.")
        return self.db.similarity_search_with_relevance_scores(query, k=k)


# ════════════════════════════════════════════════════════════════════════════
# 5.  LLM SETUP
# ════════════════════════════════════════════════════════════════════════════

def get_llm():
    """Return the best available LLM."""
    if LLM_BACKEND == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            print("[LLM] Warning: ANTHROPIC_API_KEY not set. Set it as an env var.")
        return ChatAnthropic(
            model="claude-3-haiku-20240307",
            anthropic_api_key=api_key,
            temperature=0.2,
            max_tokens=1024,
        )
    elif LLM_BACKEND == "ollama":
        print("[LLM] Using local Ollama (llama3)")
        return Ollama(model="llama3", temperature=0.2)
    else:
        raise RuntimeError(
            "No LLM backend available. Install langchain-anthropic or langchain-ollama."
        )


# ════════════════════════════════════════════════════════════════════════════
# 6.  CUSTOM RAG PROMPT
# ════════════════════════════════════════════════════════════════════════════

RAG_PROMPT_TEMPLATE = """You are an expert Space Science Explainer specialising in ISRO and 
NASA missions. Use ONLY the context provided to answer the question. 
If the answer is not in the context, say "I don't have enough information in my knowledge base."

Always structure your answer with:
1. A direct answer (2-3 sentences)
2. Key technical details from the documents
3. Timeline / dates if relevant
4. Significance / impact

Context:
{context}

Question: {question}

Answer (be accurate, cite mission names, instruments, and dates from context):"""

QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=RAG_PROMPT_TEMPLATE,
)


# ════════════════════════════════════════════════════════════════════════════
# 7.  RAG PIPELINE — MAIN CLASS
# ════════════════════════════════════════════════════════════════════════════

class ISRONASARagPipeline:
    """
    End-to-end RAG pipeline:
      load → split → embed → index → retrieve → generate → cite
    """

    def __init__(
        self,
        data_folder: str = "mission_docs",
        urls: Optional[List[Tuple[str, str]]] = None,
        top_k: int = 4,
        rebuild: bool = True,
    ):
        self.top_k   = top_k
        self.loader  = MissionDocumentLoader()
        self.splitter= MissionTextSplitter()
        self.vstore  = MissionVectorStore()
        self.llm     = get_llm()

        # ── Build or load index ──────────────────────────────────────────
        index_path = MissionVectorStore.INDEX_PATH
        if not rebuild and Path(index_path).exists():
            self.vstore.load(index_path)
        else:
            docs   = self.loader.load_all(data_folder, urls)
            chunks = self.splitter.split(docs)
            self.vstore.build(chunks)
            self.vstore.save(index_path)

        self.retriever = self.vstore.get_retriever(k=self.top_k)

    # ── 7a. Retrieve relevant chunks ─────────────────────────────────────
    def retrieve(self, query: str) -> List[Tuple[Document, float]]:
        """Return (doc, relevance_score) pairs for a query."""
        return self.vstore.similarity_search_with_score(query, k=self.top_k)

    # ── 7b. Generate answer ──────────────────────────────────────────────
    def answer(self, query: str) -> Dict:
        """
        Full RAG pipeline:
          1. Retrieve top-k chunks
          2. Build context string
          3. Call LLM with prompt
          4. Return answer + cited sources
        """
        # Step 1: retrieve
        results = self.retrieve(query)

        # Step 2: build context
        context_parts = []
        cited_sources = []
        for i, (doc, score) in enumerate(results, 1):
            src   = doc.metadata.get("source", "unknown")
            title = doc.metadata.get("title", src)
            chunk = doc.page_content.strip()
            context_parts.append(f"[Chunk {i} | {title} | relevance: {score:.2f}]\n{chunk}")
            cited_sources.append({
                "chunk_id"  : i,
                "source"    : src,
                "title"     : title,
                "agency"    : doc.metadata.get("agency", "N/A"),
                "score"     : round(score, 4),
                "preview"   : chunk[:200] + "…" if len(chunk) > 200 else chunk,
            })

        context_str = "\n\n---\n\n".join(context_parts)

        # Step 3: generate
        prompt_text = QA_PROMPT.format(context=context_str, question=query)
        response    = self.llm.invoke(prompt_text)
        answer_text = response.content if hasattr(response, "content") else str(response)

        return {
            "query"         : query,
            "answer"        : answer_text.strip(),
            "cited_sources" : cited_sources,
            "timestamp"     : datetime.now().isoformat(),
        }

    # ── 7c. Timeline extraction ──────────────────────────────────────────
    def extract_timeline(self, mission_name: str) -> Dict:
        """Extract timeline events for a specific mission."""
        query   = f"Timeline and important dates of {mission_name} mission"
        results = self.retrieve(query)
        dates   = []
        date_pattern = re.compile(
            r"(\d{1,2}\s+\w+\s+\d{4}|\w+\s+\d{4}|\d{4})[^\n]*"
        )
        for doc, _ in results:
            for match in date_pattern.finditer(doc.page_content):
                dates.append(match.group(0).strip())
        return {"mission": mission_name, "timeline_events": list(set(dates))[:15]}

    # ── 7d. Mission objectives extractor ─────────────────────────────────
    def extract_objectives(self, mission_name: str) -> str:
        """Pull mission objectives from the index."""
        query = f"What are the mission objectives of {mission_name}?"
        return self.answer(query)["answer"]

    # ── 7e. Compare missions ─────────────────────────────────────────────
    def compare_missions(self, m1: str, m2: str) -> str:
        """Compare two missions side-by-side."""
        query = (
            f"Compare {m1} and {m2} missions in terms of objectives, "
            f"instruments, outcomes, and scientific significance."
        )
        return self.answer(query)["answer"]


# ════════════════════════════════════════════════════════════════════════════
# 8.  PRETTY PRINTER
# ════════════════════════════════════════════════════════════════════════════

def print_result(result: Dict):
    """Print a RAG result to the terminal (with Rich if available)."""
    if RICH:
        console.rule("[bold cyan]🚀 RAG Answer")
        console.print(Panel(result["answer"], title="[bold green]Answer", expand=False))
        t = Table(title="📚 Cited Source Chunks", show_lines=True)
        t.add_column("#",       style="bold", width=3)
        t.add_column("Title",   style="cyan")
        t.add_column("Agency",  style="magenta")
        t.add_column("Score",   style="yellow")
        t.add_column("Preview", style="white", max_width=60)
        for s in result["cited_sources"]:
            t.add_row(
                str(s["chunk_id"]),
                s["title"],
                s["agency"],
                str(s["score"]),
                s["preview"],
            )
        console.print(t)
    else:
        sep = "=" * 72
        print(f"\n{sep}")
        print("QUERY:", result["query"])
        print(sep)
        print("ANSWER:")
        print(textwrap.fill(result["answer"], width=80))
        print(f"\n--- CITED SOURCES ({len(result['cited_sources'])}) ---")
        for s in result["cited_sources"]:
            print(f"  [{s['chunk_id']}] {s['title']} ({s['agency']}) | score={s['score']}")
            print(f"      {s['preview'][:150]}…")
        print(sep)


def save_result(result: Dict, output_file: str = "rag_output.json"):
    """Save result to JSON file."""
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n[Output] Result saved → {output_file}")


# ════════════════════════════════════════════════════════════════════════════
# 9.  INTERACTIVE Q&A LOOP
# ════════════════════════════════════════════════════════════════════════════

def interactive_qa(pipeline: ISRONASARagPipeline):
    """Run an interactive question-answer loop."""
    print("\n" + "═" * 60)
    print("  ISRO / NASA Mission Brief — Interactive Q&A")
    print("  Type 'exit' to quit | 'demo' for sample questions")
    print("═" * 60)

    sample_questions = [
        "What instruments did Chandrayaan-3 carry?",
        "What did Perseverance rover discover on Mars?",
        "What is the scientific objective of Aditya-L1?",
        "When did India's Mangalyaan reach Mars?",
        "What is the James Webb Space Telescope's orbit?",
        "Compare Chandrayaan-3 and Artemis missions.",
    ]

    while True:
        try:
            q = input("\n❓ Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if q.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break
        elif q.lower() == "demo":
            print("\nSample questions:")
            for i, sq in enumerate(sample_questions, 1):
                print(f"  {i}. {sq}")
            continue
        elif not q:
            continue

        result = pipeline.answer(q)
        print_result(result)
        save_choice = input("Save to JSON? [y/N]: ").strip().lower()
        if save_choice == "y":
            save_result(result)


# ════════════════════════════════════════════════════════════════════════════
# 10. MAIN ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("╔══════════════════════════════════════════════════╗")
    print("║  ISRO / NASA Mission Brief — RAG System          ║")
    print("║  SISTec Gandhi Nagar | Build with RAG Workshop   ║")
    print("╚══════════════════════════════════════════════════╝\n")

    # ── Initialise pipeline ──────────────────────────────────────────────
    pipeline = ISRONASARagPipeline(
        data_folder="mission_docs",   # drop PDFs / TXTs here
        top_k=4,
        rebuild=True,
    )

    # ── Demo: run predefined questions ──────────────────────────────────
    demo_queries = [
        "What were the scientific findings of Chandrayaan-3?",
        "What instruments does the Perseverance rover carry and what has it found?",
        "What is the significance of Aditya-L1 being at L1 Lagrange point?",
    ]

    print("\n" + "═" * 60)
    print("  DEMO MODE — Running sample queries")
    print("═" * 60)

    for query in demo_queries:
        result = pipeline.answer(query)
        print_result(result)
        input("\n[Press Enter for next query…]\n")

    # ── Switch to interactive mode ───────────────────────────────────────
    interactive_qa(pipeline)
