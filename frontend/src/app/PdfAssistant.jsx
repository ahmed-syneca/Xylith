import { useEffect, useRef, useState } from 'react'

const starterQuestions = [
  'Summarize the key financial figures in this report.',
  'What does the report say about revenue and expenses?',
  'Find risks, policies, or assumptions mentioned in the PDF.',
]

function App() {
  const [health, setHealth] = useState(null)
  const [documents, setDocuments] = useState([])
  const [messages, setMessages] = useState([])
  const [question, setQuestion] = useState('')
  const [uploading, setUploading] = useState(false)
  const [asking, setAsking] = useState(false)
  const [error, setError] = useState('')
  const fileInput = useRef(null)
  const chatEnd = useRef(null)

  async function refresh() {
    try {
      const [healthResponse, docsResponse] = await Promise.all([
        fetch('/api/ledgerlens/health'),
        fetch('/api/ledgerlens/documents'),
      ])
      if (healthResponse.ok) setHealth(await healthResponse.json())
      if (docsResponse.ok) setDocuments((await docsResponse.json()).documents)
    } catch {
      setHealth(null)
    }
  }

  useEffect(() => { refresh() }, [])
  useEffect(() => { chatEnd.current?.scrollIntoView({ behavior: 'smooth' }) }, [messages, asking])

  async function upload(file) {
    if (!file) return
    setError('')
    setUploading(true)
    const body = new FormData()
    body.append('file', file)
    try {
      const response = await fetch('/api/ledgerlens/documents', { method: 'POST', body })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail || 'PDF upload failed.')
      setDocuments((current) => [payload.document, ...current.filter((doc) => doc.id !== payload.document.id)])
      setMessages((current) => [...current, {
        role: 'assistant',
        answer: `Indexed ${payload.document.filename}: ${payload.document.pages} pages and ${payload.document.chunks} searchable passages. You can ask a question now.`,
        sources: [],
      }])
      await refresh()
    } catch (exception) {
      setError(exception.message)
    } finally {
      setUploading(false)
      if (fileInput.current) fileInput.current.value = ''
    }
  }

  async function ask(value = question) {
    const text = value.trim()
    if (!text || asking) return
    setError('')
    setQuestion('')
    setMessages((current) => [...current, { role: 'user', question: text }])
    setAsking(true)
    try {
      const response = await fetch('/api/ledgerlens/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: text }),
      })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail || 'Could not search the documents.')
      setMessages((current) => [...current, { role: 'assistant', ...payload }])
    } catch (exception) {
      setError(exception.message)
    } finally {
      setAsking(false)
    }
  }

  const graphReady = health?.graph_database === 'connected'

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#top" aria-label="LedgerLens home">
          <span className="brand-mark">L</span>
          <span>ledger<span className="brand-light">lens</span></span>
        </a>
        <div className="sidebar-caption">WORKSPACE</div>
        <button className="workspace-item active"><span className="nav-icon">▤</span> Finance research</button>
        <div className="sidebar-caption docs-caption">YOUR SOURCES <span>{documents.length}</span></div>
        <div className="document-list">
          {documents.length === 0 ? (
            <p className="empty-docs">Your uploaded PDFs will appear here.</p>
          ) : documents.map((doc) => (
            <div className="document-item" key={doc.id} title={doc.filename}>
              <span className="pdf-icon">PDF</span>
              <span className="document-name">{doc.filename}</span>
              <span className="doc-pages">{doc.pages}p</span>
            </div>
          ))}
        </div>
        <button className="sidebar-upload" onClick={() => fileInput.current?.click()} disabled={uploading}>
          <span>＋</span> Add finance PDF
        </button>
        <div className="sidebar-bottom">
          <div className="sidebar-caption">SEARCH STACK</div>
          <div className="stack-item"><i className="stack-dot violet" /> MiniLM · Qdrant</div>
          <div className="stack-item"><i className={`stack-dot ${graphReady ? 'green' : 'amber'}`} /> Neo4j graph</div>
          <div className="stack-item"><i className="stack-dot blue" /> Finance ontology</div>
          <div className="user-chip"><span className="avatar">V</span><span>Private workspace</span><span className="lock">⌑</span></div>
        </div>
      </aside>

      <main className="main-panel" id="top">
        <header className="topbar">
          <div className="breadcrumb">Workspace <span>/</span> <strong>Finance research</strong></div>
          <div className="topbar-right">
            <span className="secure-label"><span>⌑</span> Local document index</span>
            <span className="avatar small">V</span>
          </div>
        </header>

        <section className="content">
          <div className="welcome-row">
            <div>
              <div className="eyebrow"><span className="sparkle">✳</span> FINANCE KNOWLEDGE ASSISTANT</div>
              <h1>Make sense of your<br /><em>financial documents.</em></h1>
              <p className="subhead">Ask questions across reports and policies. Answers are grounded in the pages you upload.</p>
            </div>
            <div className="hero-art" aria-hidden="true">
              <div className="art-orbit orbit-one" /><div className="art-orbit orbit-two" />
              <div className="art-card"><div className="art-lines"><b /><b /><b /></div><span>↗</span></div>
              <div className="art-node node-a" /><div className="art-node node-b" /><div className="art-node node-c" />
            </div>
          </div>

          <div className="status-strip">
            <div className="status-cell"><span className="status-symbol indigo">⌕</span><div><b>Semantic retrieval</b><small>{health?.embedding_model ? 'MiniLM embeddings ready' : 'Waiting for API'}</small></div><span className={`state-pill ${health ? 'state-good' : 'state-wait'}`}>{health ? 'Ready' : 'Offline'}</span></div>
            <div className="status-divider" />
            <div className="status-cell"><span className="status-symbol mint">⤳</span><div><b>Knowledge graph</b><small>{graphReady ? 'Entity links enabled' : 'Connect Neo4j to enable'}</small></div><span className={`state-pill ${graphReady ? 'state-good' : 'state-wait'}`}>{graphReady ? 'Ready' : 'Setup'}</span></div>
            <div className="status-divider" />
            <div className="status-cell"><span className="status-symbol gold">◈</span><div><b>Finance ontology</b><small>7 concepts · 4 relationships</small></div><span className="state-pill state-good">Active</span></div>
          </div>

          <div className="work-area">
            <section className="chat-card">
              <div className="chat-heading">
                <div className="assistant-avatar">✳</div>
                <div><h2>Ask your documents</h2><p>Answers include source pages and retrieval evidence</p></div>
                <button className="icon-button" title="Refresh status" onClick={refresh}>↻</button>
              </div>
              <div className="chat-body">
                {messages.length === 0 ? (
                  <div className="empty-state">
                    <div className="empty-illustration"><span className="paper back" /><span className="paper front"><i /><i /><i /><i /></span><span className="magnify">⌕</span></div>
                    <h3>{documents.length ? 'Your documents are ready.' : 'Start with a finance PDF.'}</h3>
                    <p>{documents.length ? 'Ask about figures, policies, risks, or definitions in your sources.' : 'Upload a report, statement, or policy. Selectable text PDFs work best; scanned PDFs need OCR.'}</p>
                    {!documents.length && <button className="primary-button" onClick={() => fileInput.current?.click()} disabled={uploading}>{uploading ? <><span className="spinner" /> Indexing PDF…</> : <>＋ Upload a PDF</>}</button>}
                    {documents.length > 0 && <div className="suggestions">{starterQuestions.map((item) => <button key={item} onClick={() => ask(item)}>{item}<span>↗</span></button>)}</div>}
                    <div className="privacy-note"><span>⌑</span> Files are indexed locally; no chat provider is called unless you configure one.</div>
                  </div>
                ) : (
                  <div className="message-list">
                    {messages.map((message, index) => (
                      <article className={`message ${message.role}`} key={`${message.role}-${index}`}>
                        {message.role === 'user' ? <div className="user-bubble">{message.question}</div> : (
                          <div className="assistant-message">
                            <div className="assistant-avatar mini">✳</div>
                            <div className="message-content">
                              <div className="answer-text">{message.answer}</div>
                              {message.sources?.length > 0 && <div className="sources"><div className="sources-heading">SOURCES <span>{message.sources.length}</span></div>
                                {message.sources.map((source, sourceIndex) => <div className="source-card" key={`${source.filename}-${source.page}-${sourceIndex}`}>
                                  <div className="source-meta"><span className="pdf-icon">PDF</span><b>{source.filename}</b><span>Page {source.page || '—'}</span><span className="retrieval-tag">{source.retrieved_by?.join(' + ')}</span></div>
                                  <p>{source.excerpt}</p>
                                  {source.entities?.length > 0 && <div className="entity-tags">{source.entities.map((entity) => <span key={entity}>{entity}</span>)}</div>}
                                </div>)}
                              </div>}
                              {message.mode === 'retrieved_evidence' && <div className="mode-note">Evidence-only mode · add a chat model in backend/.env to synthesize answers</div>}
                            </div>
                          </div>
                        )}
                      </article>
                    ))}
                    {asking && <div className="thinking"><span className="assistant-avatar mini">✳</span><span className="typing"><i /><i /><i /></span><small>Searching vector + graph context…</small></div>}
                    <div ref={chatEnd} />
                  </div>
                )}
              </div>
              {error && <div className="error-banner"><span>!</span>{error}<button onClick={() => setError('')}>Dismiss</button></div>}
              <form className="composer" onSubmit={(event) => { event.preventDefault(); ask() }}>
                <button type="button" className="attach-button" title="Upload PDF" onClick={() => fileInput.current?.click()}>＋</button>
                <input value={question} onChange={(event) => setQuestion(event.target.value)} placeholder={documents.length ? 'Ask a question about your finance PDFs…' : 'Upload a PDF to start asking questions'} disabled={!documents.length || asking} />
                <button type="submit" className="send-button" disabled={!documents.length || !question.trim() || asking} aria-label="Send question">↑</button>
              </form>
              <div className="composer-foot"><span>LedgerLens can make mistakes. Verify important figures against the cited page.</span><span>Enter to send</span></div>
            </section>

            <aside className="right-rail">
              <div className="rail-card upload-card">
                <div className="rail-heading"><span className="rail-icon lavender">↥</span><div><h3>Source library</h3><p>{documents.length} finance {documents.length === 1 ? 'document' : 'documents'}</p></div></div>
                <div className="library-stats"><div><strong>{documents.reduce((sum, doc) => sum + doc.pages, 0)}</strong><span>pages</span></div><div><strong>{documents.reduce((sum, doc) => sum + doc.chunks, 0)}</strong><span>passages</span></div></div>
                <button className="outline-button" onClick={() => fileInput.current?.click()} disabled={uploading}>{uploading ? 'Indexing…' : '＋ Add PDF'}</button>
                {documents.some((doc) => !doc.graph_indexed) && <p className="rail-warning">Graph is offline. Vector search remains available.</p>}
              </div>
              <div className="rail-card ontology-card">
                <div className="rail-heading"><span className="rail-icon mint-bg">⌘</span><div><h3>Finance ontology</h3><p>Shared meaning for retrieval</p></div></div>
                <div className="ontology-map"><div className="ontology-main">Document</div><div className="ontology-branches"><span>HAS_PAGE → Page</span><span>HAS_CHUNK → Passage</span><span>MENTIONS → Entity</span><span>Entity → Account · Metric · Policy</span></div></div>
                <div className="ontology-foot"><span className="green-dot" /> Applied during ingestion & context assembly</div>
              </div>
              <div className="rail-card how-card"><div className="how-title">HOW IT WORKS <span>3 steps</span></div><div className="how-step"><b>1</b><p><strong>Extract</strong><small>PDF text is split into page-aware passages</small></p></div><div className="how-step"><b>2</b><p><strong>Connect</strong><small>MiniLM vectors + Neo4j entity links</small></p></div><div className="how-step"><b>3</b><p><strong>Construct</strong><small>Relevant evidence is packaged with citations</small></p></div></div>
            </aside>
          </div>
          <footer className="page-footer">LEDGERLENS <span>•</span> Local-first finance document assistant</footer>
        </section>
      </main>

      <input ref={fileInput} className="hidden-input" type="file" accept="application/pdf,.pdf" onChange={(event) => upload(event.target.files?.[0])} />
    </div>
  )
}

export default App
