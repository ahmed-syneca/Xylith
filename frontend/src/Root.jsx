import { useEffect } from 'react'
import '@fontsource-variable/plus-jakarta-sans'
import '@fontsource-variable/fira-code'
import './nav.css'
import logo from './assets/syneca-logo.png'
import RetrievalSearch from './search/RetrievalSearch.jsx'

export default function Root() {
  useEffect(() => { document.body.dataset.page = 'search' }, [])  // the light Syneca theme
  return <>
    <header className="top-nav">
      <a className="wordmark" href="#search" aria-label="Syneca, home"><img src={logo} alt="Syneca" width="120" height="28" /></a>
      <nav aria-label="Sections">
        <a href="#search" aria-current="page">Image search</a>
      </nav>
    </header>
    <RetrievalSearch />
  </>
}
