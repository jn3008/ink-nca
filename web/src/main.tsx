import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { Engine } from './engine/Engine';
import App from './App';
import './styles.css';

// One simulation per page, started outside React so re-renders (and StrictMode's double effects) never restart it.
const engine = new Engine(location.search);
void engine.start();

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App engine={engine} />
  </StrictMode>,
);
