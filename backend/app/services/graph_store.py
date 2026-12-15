import os

from neo4j import GraphDatabase

from app.services.ontology import extract_concepts


class GraphStore:
    """Neo4j persistence for finance ontology entities and document provenance."""

    def __init__(self):
        self.uri = os.getenv("NEO4J_URI", "")
        self.user = os.getenv("NEO4J_USER", "neo4j")
        self.password = os.getenv("NEO4J_PASSWORD", "")
        self.driver = None
        self.connected = False
        self.error = "Configure Neo4j in backend/.env to enable graph context."

    def connect(self):
        if not self.uri or not self.password:
            return False
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            self.driver.verify_connectivity()
            with self.driver.session() as session:
                session.run("CREATE CONSTRAINT finance_document_id IF NOT EXISTS FOR (n:Document) REQUIRE n.id IS UNIQUE")
                session.run("CREATE CONSTRAINT finance_chunk_id IF NOT EXISTS FOR (n:Chunk) REQUIRE n.id IS UNIQUE")
                session.run("CREATE CONSTRAINT finance_entity_key IF NOT EXISTS FOR (n:Entity) REQUIRE n.key IS UNIQUE")
            self.connected = True
            self.error = ""
        except Exception as exc:
            self.connected = False
            self.error = str(exc)
            if self.driver is not None:
                self.driver.close()
                self.driver = None
        return self.connected

    @staticmethod
    def _entity_key(name: str, label: str) -> str:
        return f"{label}:{name.casefold()}"

    def add_document(self, document_id: str, filename: str, chunks: list[dict]):
        if not self.connected or self.driver is None:
            return
        with self.driver.session() as session:
            session.run(
                "MERGE (d:Document {id: $id}) SET d.filename = $filename, d.ontology = 'FinanceDocument'",
                id=document_id, filename=filename,
            )
            for item in chunks:
                session.run(
                    """
                    MERGE (d:Document {id: $document_id})
                    MERGE (p:Page {key: $page_key}) SET p.number = $page
                    MERGE (d)-[:HAS_PAGE]->(p)
                    MERGE (c:Chunk {id: $chunk_id}) SET c.text = $text, c.page = $page
                    MERGE (p)-[:HAS_CHUNK]->(c)
                    """,
                    document_id=document_id,
                    page_key=f"{document_id}:{item['page']}",
                    page=item["page"], chunk_id=item["chunk_id"], text=item["text"],
                )
                for name, label in extract_concepts(item["text"]):
                    session.run(
                        """
                        MATCH (c:Chunk {id: $chunk_id})
                        MERGE (e:Entity {key: $key})
                        SET e.name = $name, e.kind = $kind
                        MERGE (c)-[:MENTIONS]->(e)
                        """,
                        chunk_id=item["chunk_id"],
                        key=self._entity_key(name, label), name=name, kind=label,
                    )

    def search_context(self, question: str, limit: int = 8) -> list[dict]:
        if not self.connected or self.driver is None:
            return []
        words = [word.strip(".,?!:;()[]{}\"'").casefold() for word in question.split()]
        words = [word for word in words if len(word) > 3]
        if not words:
            return []
        with self.driver.session() as session:
            records = session.run(
                """
                MATCH (c:Chunk)-[:MENTIONS]->(e:Entity)
                WHERE any(term IN $terms WHERE toLower(e.name) CONTAINS term OR term CONTAINS toLower(e.name))
                MATCH (d:Document)-[:HAS_PAGE]->(p:Page)-[:HAS_CHUNK]->(c)
                RETURN DISTINCT c.id AS chunk_id, c.text AS text, c.page AS page,
                       d.filename AS filename, collect(DISTINCT e.name) AS entities
                LIMIT $limit
                """,
                terms=words, limit=limit,
            )
            return [record.data() for record in records]

    def close(self):
        if self.driver is not None:
            self.driver.close()
        self.connected = False
