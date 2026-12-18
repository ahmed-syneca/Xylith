import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './ledgerlens.css'
import App from './app/PdfAssistant.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
