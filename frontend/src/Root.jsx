import { useEffect, useState } from 'react'
import '@fontsource-variable/plus-jakarta-sans'
import '@fontsource-variable/fira-code'
import './nav.css'
import logo from './assets/syneca-logo.png'
import App from './App.jsx'
import RetrievalSearch from './search/RetrievalSearch.jsx'

const isSearch = () => window.location.hash.startsWith('#search')

export default function Root() {
  const [search, setSearch] = useState(isSearch())
  useEffect(() => {
    const onHash = () => setSearch(isSearch())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])
  useEffect(() => {  // the search page uses the light Syneca theme; the studio keeps its own dark theme
    document.body.dataset.page = search ? 'search' : 'studio'
  }, [search])
  return <>
    <header className="top-nav">
      <a className="wordmark" href="#" aria-label="Syneca, home"><img src={logo} alt="Syneca" width="120" height="28" /></a>
      <nav aria-label="Sections">
        <a href="#" aria-current={search ? undefined : 'page'}>Knowledge studio</a>
        <a href="#search" aria-current={search ? 'page' : undefined}>Image search</a>
        <a href="/ledgerlens.html">Finance PDFs</a>
      </nav>
    </header>
    {search ? <RetrievalSearch /> : <App />}
  </>
}
