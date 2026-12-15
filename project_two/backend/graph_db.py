from __future__ import annotations

import json
from pathlib import Path
from threading import RLock
from typing import Any

import kuzu


class GraphStore:
    def __init__(self, db_path: str | Path):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = kuzu.Database(str(db_path))
        self.conn = kuzu.Connection(self.db)
        self.lock = RLock()
        self._schema()
##connection of kuzu
    def _query(self, cypher: str, params: dict[str, Any] | None = None):
        with self.lock:
            result = self.conn.execute(cypher, params or {})
            columns = result.get_column_names()
            rows = []
            while result.has_next():
                rows.append(dict(zip(columns, result.get_next())))
            return rows

    def _schema(self):
        for query in [
            "CREATE NODE TABLE IF NOT EXISTS Workspace(id STRING, name STRING, PRIMARY KEY(id))",
            "CREATE NODE TABLE IF NOT EXISTS Asset(id STRING, workspace_id STRING, filename STRING, media_type STRING, metadata STRING, text STRING, status STRING, approved BOOLEAN, asset_path STRING, created_at STRING, PRIMARY KEY(id))",
            "CREATE NODE TABLE IF NOT EXISTS Entity(id STRING, workspace_id STRING, name STRING, kind STRING, PRIMARY KEY(id))",
            "CREATE REL TABLE IF NOT EXISTS CONTAINS(FROM Workspace TO Asset)",
            "CREATE REL TABLE IF NOT EXISTS MENTIONS(FROM Asset TO Entity)",
        ]:
            self._query(query)

    def status(self):
        return {"database": "Kuzu", "status": "connected"}

    def create_workspace(self, workspace_id: str, name: str):
        self._query("MERGE (w:Workspace {id:$id}) SET w.name=$name", {"id": workspace_id, "name": name})

    def delete_workspace(self, workspace_id: str):
        self._query("MATCH (e:Entity {workspace_id:$id}) DETACH DELETE e", {"id": workspace_id})
        self._query("MATCH (w:Workspace {id:$id}) OPTIONAL MATCH (w)-[:CONTAINS]->(a:Asset) DETACH DELETE a,w", {"id": workspace_id})

    def upsert_assets(self, workspace_id: str, assets: list[dict[str, Any]]):
        for asset in assets:
            params = {"id": asset["id"], "workspace_id": workspace_id, "filename": asset["filename"],
                      "media_type": asset["media_type"], "metadata": __import__("json").dumps(asset["metadata"], ensure_ascii=False),
                      "text": asset["text"], "status": asset["status"], "approved": asset["approved"],
                      "asset_path": asset.get("asset_path", ""), "created_at": asset.get("created_at", "")}
            self._query("MERGE (a:Asset {id:$id}) SET a.workspace_id=$workspace_id,a.filename=$filename,a.media_type=$media_type,a.metadata=$metadata,a.text=$text,a.status=$status,a.approved=$approved,a.asset_path=$asset_path,a.created_at=$created_at WITH a MATCH (w:Workspace {id:$workspace_id}) MERGE (w)-[:CONTAINS]->(a)", params)
            terms = set()
            for value in asset.get("metadata", {}).values():
                if isinstance(value, str) and value.strip() and len(value) < 160:
                    terms.add((value.strip(), "metadata"))
            for term in asset.get("text", "").split():
                clean = term.strip(".,;:!?()[]{}\"'")
                if len(clean) > 3 and clean[:1].isupper():
                    terms.add((clean[:120], "ocr_term"))
            for name, kind in list(terms)[:80]:
                entity_id = f"{workspace_id}:{kind}:{name.casefold()}"
                self._query("MERGE (e:Entity {id:$eid}) SET e.workspace_id=$wid,e.name=$name,e.kind=$kind WITH e MATCH (a:Asset {id:$aid}) MERGE (a)-[:MENTIONS]->(e)",
                            {"eid": entity_id, "wid": workspace_id, "name": name, "kind": kind, "aid": asset["id"]})

    def list_assets(self, workspace_id: str):
        rows = self._query(
            "MATCH (w:Workspace {id:$id})-[:CONTAINS]->(a:Asset) "
            "RETURN a.id AS id,a.workspace_id AS workspace_id,a.filename AS filename,"
            "a.media_type AS media_type,a.metadata AS metadata,a.text AS text,"
            "a.status AS status,a.approved AS approved,a.asset_path AS asset_path,a.created_at AS created_at",
            {"id": workspace_id},
        )
        out = []
        for row in rows:
            item = dict(row)
            try:
                import json
                item["metadata"] = json.loads(item.get("metadata", "{}"))
            except Exception:
                item["metadata"] = {}
            out.append(item)
        return out

    def get_asset(self, workspace_id: str, asset_id: str):
        """Fetch one asset for preview without scanning every workspace asset."""
        rows = self._query(
            "MATCH (w:Workspace {id:$wid})-[:CONTAINS]->(a:Asset {id:$aid}) "
            "RETURN a.id AS id,a.workspace_id AS workspace_id,a.filename AS filename,"
            "a.media_type AS media_type,a.metadata AS metadata,a.text AS text,"
            "a.status AS status,a.approved AS approved,a.asset_path AS asset_path,"
            "a.created_at AS created_at",
            {"wid": workspace_id, "aid": asset_id},
        )
        if not rows:
            return None
        item = dict(rows[0])
        try:
            item["metadata"] = json.loads(item.get("metadata") or "{}")
        except (TypeError, json.JSONDecodeError):
            item["metadata"] = {}
        return item

    def update_asset(self, workspace_id: str, asset_id: str, changes: dict[str, Any]):
        current = self.get_asset(workspace_id, asset_id)
        if not current:
            from fastapi import HTTPException
            raise HTTPException(404, "Asset not found")
        current.update(changes)
        if "metadata" in changes:
            # Replace links for this corrected asset only. Rebuilding every
            # entity in a large workspace made the review action appear stuck.
            self._query(
                "MATCH (a:Asset {id:$aid, workspace_id:$wid})-[r:MENTIONS]->(e:Entity) DELETE r",
                {"aid": asset_id, "wid": workspace_id},
            )
        self.upsert_assets(workspace_id, [current])
        return self.get_asset(workspace_id, asset_id)

    def search(self, query: str, workspace_id: str, limit: int):
        terms = [t.casefold() for t in query.split() if len(t) > 2]
        if not terms:
            return []
        rows = self._query(
            "MATCH (w:Workspace {id:$wid})-[:CONTAINS]->(a:Asset) "
            "WHERE any(t IN $terms WHERE contains(lower(a.filename),t) OR contains(lower(a.text),t) OR contains(lower(a.metadata),t)) "
            "RETURN a.id AS id,a.filename AS filename,a.media_type AS media_type,"
            "a.metadata AS metadata,a.text AS text,a.status AS status,a.approved AS approved LIMIT $limit",
            {"wid": workspace_id, "terms": terms, "limit": limit},
        )
        for row in rows:
            try:
                row["metadata"] = json.loads(row.get("metadata") or "{}")
            except json.JSONDecodeError:
                row["metadata"] = {}
        return rows

    def snapshot(self, workspace_id: str, limit: int):
        assets = self.list_assets(workspace_id)[:limit]
        entities = self.list_entities(workspace_id)[:limit]
        relationships = self.list_relationships(workspace_id)[:limit]
        return {"nodes": [{"id": a["id"], "label": a.get("filename"), "type": "Asset"} for a in assets] + entities,
                "edges": relationships}

    def list_entities(self, workspace_id: str):
        rows = self._query("MATCH (e:Entity {workspace_id:$wid}) RETURN e.id AS id,e.name AS label,e.kind AS type", {"wid": workspace_id})
        return [dict(row) for row in rows]

    def list_relationships(self, workspace_id: str):
        rows = self._query("MATCH (a:Asset)-[:MENTIONS]->(e:Entity) WHERE a.workspace_id=$wid RETURN a.id AS source,e.id AS target", {"wid": workspace_id})
        return [{"source": r["source"], "target": r["target"], "type": "MENTIONS"} for r in rows]
