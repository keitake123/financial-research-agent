import { useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import './App.css'

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'

// Node name -> display label + which engine runs it (reinforces the hybrid architecture story).
const STEP_META: Record<string, { label: string; engine: string; color: string }> = {
  planner: { label: 'Planner', engine: 'gpt-4o-mini', color: 'var(--accent)' },
  gate: { label: 'Relevance Gate', engine: 'fine-tuned 1B', color: 'var(--purple)' },
  executor: { label: 'Executor', engine: 'Finnhub', color: 'var(--green)' },
  handle_failure: { label: 'Self-Correct', engine: 'gpt-4o-mini', color: 'var(--amber)' },
  synthesize: { label: 'Synthesize', engine: 'gpt-4o-mini', color: 'var(--accent)' },
  critic: { label: 'Critic', engine: 'gpt-4o-mini', color: 'var(--accent)' },
}

type TraceEvent = { step: string; text: string }
type Status = 'idle' | 'streaming' | 'done' | 'error'

const EXAMPLES = [
  'Give me a full research brief on Apple',
  "What's the latest news on Tesla?",
  'Key financial metrics for Microsoft',
]

function App() {
  const [query, setQuery] = useState('')
  const [trace, setTrace] = useState<TraceEvent[]>([])
  const [brief, setBrief] = useState('')
  const [error, setError] = useState('')
  const [status, setStatus] = useState<Status>('idle')
  const esRef = useRef<EventSource | null>(null)

  function run(q: string) {
    const request = q.trim()
    if (!request || status === 'streaming') return

    esRef.current?.close()
    setTrace([])
    setBrief('')
    setError('')
    setStatus('streaming')

    const es = new EventSource(`${API}/research/stream?q=${encodeURIComponent(request)}`)
    esRef.current = es
    let finished = false

    es.onmessage = (e) => {
      const ev = JSON.parse(e.data)
      if (ev.type === 'trace') {
        setTrace((prev) => [...prev, { step: ev.step, text: ev.text }])
      } else if (ev.type === 'brief') {
        setBrief(ev.text)
      } else if (ev.type === 'error') {
        setError(ev.text)
        setStatus('error')
      } else if (ev.type === 'done') {
        finished = true
        setStatus((s) => (s === 'error' ? s : 'done'))
        es.close()
      }
    }

    // EventSource auto-reconnects on close; guard against re-running the whole agent.
    es.onerror = () => {
      es.close()
      if (!finished) {
        setError('Connection to the agent was lost. Is the backend running?')
        setStatus('error')
      }
    }
  }

  const busy = status === 'streaming'

  return (
    <>
      <header className="masthead">
        <div className="brand">
          <span className="logo-dot" />
          <h1>Financial Research Agent</h1>
        </div>
        <p className="tagline">
          A hybrid multi-agent system. An OpenAI planner decides what to look up, a
          self-hosted <strong>fine-tuned 1B function-calling model</strong> validates tool
          relevance, live market data is fetched, and the agent self-critiques and revises.
          Watch it reason in real time.
        </p>
      </header>

      <form
        className="ask"
        onSubmit={(e) => {
          e.preventDefault()
          run(query)
        }}
      >
        <input
          type="text"
          value={query}
          placeholder="e.g. Give me a research brief on Apple"
          onChange={(e) => setQuery(e.target.value)}
          disabled={busy}
        />
        <button type="submit" disabled={busy || !query.trim()}>
          {busy ? 'Researching…' : 'Research'}
        </button>
      </form>

      <div className="examples">
        {EXAMPLES.map((ex) => (
          <button
            key={ex}
            className="chip"
            disabled={busy}
            onClick={() => {
              setQuery(ex)
              run(ex)
            }}
          >
            {ex}
          </button>
        ))}
      </div>

      {(trace.length > 0 || busy) && (
        <section className="panel">
          <div className="panel-head">
            <span>Agent trace</span>
            {busy && <span className="live">● live</span>}
          </div>
          <ol className="trace">
            {trace.map((ev, i) => {
              const meta = STEP_META[ev.step] ?? {
                label: ev.step,
                engine: '',
                color: 'var(--text-faint)',
              }
              return (
                <li key={i} className="trace-row">
                  <span className="dot" style={{ background: meta.color }} />
                  <div className="trace-body">
                    <div className="trace-top">
                      <span className="step-label" style={{ color: meta.color }}>
                        {meta.label}
                      </span>
                      {meta.engine && <span className="engine">{meta.engine}</span>}
                    </div>
                    <span className="trace-text">{ev.text}</span>
                  </div>
                </li>
              )
            })}
            {busy && (
              <li className="trace-row thinking">
                <span className="dot pulse" />
                <span className="trace-text dim">thinking…</span>
              </li>
            )}
          </ol>
        </section>
      )}

      {error && <div className="error-banner">⚠ {error}</div>}

      {brief && (
        <section className="panel brief-panel">
          <div className="panel-head">
            <span>Research brief</span>
          </div>
          <div className="brief markdown">
            <ReactMarkdown>{brief}</ReactMarkdown>
          </div>
        </section>
      )}

      <footer className="foot">
        Built with LangGraph · FastAPI · a fine-tuned Llama-3.2-1B ·{' '}
        <a href="https://github.com/keitake123/llama-function-calling-study" target="_blank" rel="noreferrer">
          the model study
        </a>
      </footer>
    </>
  )
}

export default App
