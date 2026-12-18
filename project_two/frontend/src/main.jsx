import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.jsx'
import RetrievalSearch from './search/RetrievalSearch.jsx'
import './App.css'

const isSearch = () => window.location.hash.startsWith('#search')

function Root() {
  const [search, setSearch] = useState(isSearch())
  useEffect(() => {
    const onHash = () => setSearch(isSearch())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])
  return <>
    <nav className="top-nav">
      <a href="#" className={search ? '' : 'active'}>Knowledge studio</a>
      <a href="#search" className={search ? 'active' : ''}>Image search</a>
    </nav>
    {search ? <RetrievalSearch /> : <App />}
  </>
}

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <Root />
  </StrictMode>,
)
