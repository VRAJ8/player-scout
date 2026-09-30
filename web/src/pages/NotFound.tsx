import { Link } from 'react-router'
import { Pitch, SplitWords } from '../components/fx'
import { Page } from '../components/shell'
import { useTitle } from '../components/title'

export default function NotFound() {
  useTitle('Not found')
  return (
    <Page>
      <div className="wrap narrow not-found">
        <Pitch className="nf-pitch" duration={1.6} />
        <p className="eyebrow">404</p>
        <h1 className="page-title"><SplitWords text="Offside. Nothing here." /></h1>
        <p className="muted">That page doesn’t exist.</p>
        <Link to="/" className="btn">Back to kick-off</Link>
      </div>
    </Page>
  )
}
