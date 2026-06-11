// ==UserScript==
// @name         AI Copilot Widget Injector
// @namespace    http://tampermonkey.net/
// @version      0.1.0
// @description  Внедряет AI Copilot Widget в интерфейс Битрикс24
// @author       AI Copilot Team
// @match        https://*.bitrix24.ru/*
// @grant        none
// ==/UserScript==

(function() {
    'use strict';

    const widget = document.createElement('ai-copilot-widget');
    widget.style.position = 'fixed';
    widget.style.zIndex = '999999';
    document.body.appendChild(widget);

    const script = document.createElement('script');
    script.src = 'http://localhost:5173/src/CopilotWidget.tsx';
    script.type = 'module';
    document.head.appendChild(script);

    console.log('[Injector] AI Copilot Widget injected successfully');
})();
