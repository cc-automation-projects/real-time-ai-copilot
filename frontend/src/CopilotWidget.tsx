import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import './index.css';

class CopilotWidgetElement extends HTMLElement {
  private root: ShadowRoot;
  private reactRoot: ReactDOM.Root | null = null;

  constructor() {
    super();
    this.root = this.attachShadow({ mode: 'open' });

    const container = document.createElement('div');
    container.id = 'copilot-react-root';
    this.root.appendChild(container);
  }

  connectedCallback() {
    this.reactRoot = ReactDOM.createRoot(this.root.getElementById('copilot-react-root')!);
    this.reactRoot.render(
      <React.StrictMode>
        <App />
      </React.StrictMode>
    );
  }

  disconnectedCallback() {
    if (this.reactRoot) {
      this.reactRoot.unmount();
    }
  }
}

if (!customElements.get('ai-copilot-widget')) {
  customElements.define('ai-copilot-widget', CopilotWidgetElement);
}

export default CopilotWidgetElement;
