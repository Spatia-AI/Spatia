'use strict';

const fs      = require('node:fs');
const http    = require('node:http');
const path    = require('node:path');
const site    = path.resolve(__dirname, '..');
const project = path.resolve(site, '..');

const projectName = 'Spatia';
const siteTitle   = projectName + ' Documentation';
const github      = 'https://github.com/Spatia-AI/Spatia';
const headerFile  = 'include/spatia.h';
const entriesDir  = 'docs/content/functions';
const logo        = 'assets/images/logo-spatia.svg';
const interFont   = 'assets/fonts/InterVariable.woff2';

const functionsUrl = 'reference/index';
const typesUrl     = 'reference/types';
const buildingUrl  = 'building';
const trainingUrl  = 'training';
const sourcesUrl   = 'sources';

// A group of functions goes in the header from its first function to the first one of the next group
const groups = [
  { slug: 'memory',    first: 'bn_alloc',          title: 'Memory and files' },
  { slug: 'version',   first: 'bn_code',           title: 'Version' },
  { slug: 'norms',     first: 'bn_norm',           title: 'Matrices and norms' },
  { slug: 'random',    first: 'bn_rng_seed',       title: 'Random numbers' },
  { slug: 'adam',      first: 'bn_adam_new',       title: 'Adam' },
  { slug: 'network',   first: 'bn_rnn_size',       title: 'Recurrent network' },
  { slug: 'buffers',   first: 'bn_buffer_new',     title: 'Buffers' },
  { slug: 'text',      first: 'bn_text_load',      title: 'Text' },
  { slug: 'tokenizer', first: 'bn_tok_new',        title: 'Tokenizer' },
  { slug: 'model',     first: 'bn_lm_layers',      title: 'Language model' },
  { slug: 'reading',   first: 'bn_lm_run_new',     title: 'Reading a text' },
  { slug: 'writing',   first: 'bn_lm_reply',       title: 'Writing a text' },
  { slug: 'scoring',   first: 'bn_lm_bits',        title: 'Scoring' },
  { slug: 'trainer',   first: 'bn_lm_trainer_new', title: 'Trainer' },
  { slug: 'files',     first: 'bn_lm_save',        title: 'Model files' },
].map(group => ({ ...group, url: 'reference/' + group.slug }));

const referenceNavigation = [...groups, { url: typesUrl, title: 'Types' }]
  .sort((a, b) => a.title.localeCompare(b.title, 'en'));

// The links between the files of the repository that have a page here
const filePages = new Map([['tools/README.md', trainingUrl]]);

const htmlChars = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };

const read   = file => fs.readFileSync(path.join(project, file), 'utf8').replace(/\r\n/g, '\n');
const escape = text => String(text).replace(/[&<>"']/g, c => htmlChars[c]);
const slug   = text => text.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');

// Split the $DOC$ block of a file into its sections; a program after the block is the example
function readDocBlock(file) {
  const source  = read(file);
  const comment = source.match(/\/\*(?:(?!\*\/)[\s\S])*?\$DOC\$((?:(?!\*\/)[\s\S])*?)\$DOCEND\$(?:(?!\*\/)[\s\S])*?\*\//);
  if (!comment) throw Error(file + ': missing documentation block $DOC$ ... $DOCEND$');

  const body     = comment[1].replace(/^[ \t]*\*[ \t]?/gm, '');
  const sections = new Map();
  const markers  = [...body.matchAll(/^[ \t]*\$([A-Z]+)\$[ \t]*$/gm)];
  markers.forEach((marker, i) => {
    sections.set(marker[1], body.slice(marker.index + marker[0].length, markers[i + 1]?.index).trim());
  });

  const program = source.slice(comment.index + comment[0].length).trim();
  if (program && !sections.get('EXAMPLES')) sections.set('EXAMPLES', program);
  return sections;
}

// Read the functions of the header with their comments and put each one in its group
function readFunctions(header) {
  const prototype = /^(?:\/\/ ([^\n]+)\n)?((?!typedef\b)[A-Za-z_][^;{}()#\n]*?\b(bn_\w+)\([^;{}]*?\);)/gm;
  let group = -1;
  const functions = [...header.matchAll(prototype)].map(([, summary, signature, name]) => {
    if (!summary) throw Error(headerFile + ': ' + name + ' has no comment above it');
    if (groups[group + 1]?.first === name) group++;
    if (group < 0) throw Error(headerFile + ': ' + name + ' stands before the first group');
    return { name, summary, signature, group: groups[group], url: 'reference/' + name, sections: new Map() };
  });
  if (group < groups.length - 1)
    throw Error(headerFile + ': the group ' + groups[group + 1].title + ' does not start with ' + groups[group + 1].first);
  return functions;
}

// Add the longer descriptions from docs/content/functions
function addDescriptions(functions) {
  const directory = path.join(project, entriesDir);
  if (!fs.existsSync(directory)) return;

  for (const filename of fs.readdirSync(directory).filter(name => name.endsWith('.c'))) {
    const file     = entriesDir + '/' + filename;
    const sections = readDocBlock(file);
    const entry    = functions.find(({ name }) => name === sections.get('NAME'));
    if (!entry) throw Error(file + ': ' + headerFile + ' does not declare ' + sections.get('NAME'));
    entry.sections = sections;
  }
}

// Read the types of the header and tell which kind each of them is
function readTypes(header) {
  const typedef = /^typedef (?:struct\n\{[^}]*\} (\w+);|struct \w+ (\w+);|[^;{}]*?\(\*(\w+)\)\([^;{}]*\);|[^;{}()]* (\w+);)/gm;
  return [...header.matchAll(typedef)].map(([code, structure, opaque, callback, number]) => ({
    name: structure ?? opaque ?? callback ?? number,
    kind: structure ? 'structure' : opaque ? 'opaque' : callback ? 'callback' : 'number',
    code,
  }));
}

// Read everything the pages need, again for every request, so that the preview shows the current files
function loadDocs() {
  const header    = read(headerFile);
  const functions = readFunctions(header);
  addDescriptions(functions);
  const types     = readTypes(header);
  const targets   = new Map([
    ...functions.map(({ name, url }) => [name, url]),
    ...types.map(({ name }) => [name, typesUrl + '#' + name]),
  ]);
  return { header, functions, types, targets, readme: read('README.md'), tools: read('tools/README.md') };
}

// Turn code, links and names of the library inside a line into HTML
function inline(text, docs, base) {
  const pattern = /`([^`\n]+)`|\[([^\]\n]+)\]\(([^)\s]+)\)|(https?:\/\/[^\s<]*[^\s<.,;)])|\b(bn_\w+(?:\(\))?)/g;
  const link    = (url, body) => '<a href="' + escape(url) + '">' + body + '</a>';
  const name    = word => {
    const code = '<code>' + escape(word) + '</code>';
    const url  = docs.targets.get(word.replace('()', ''));
    return url ? link(base + url, code) : code;
  };
  const address = url => {
    if (/^https?:/.test(url)) return url;
    return filePages.has(url) ? base + filePages.get(url) : github + '/blob/main/' + url;
  };

  let html   = '';
  let offset = 0;
  for (const match of text.matchAll(pattern)) {
    const [all, code, label, target, url, word] = match;
    html += escape(text.slice(offset, match.index));
    if (code)       html += name(code);
    else if (label) html += link(address(target), escape(label));
    else if (url)   html += link(url, escape(url));
    else            html += name(word);
    offset = match.index + all.length;
  }
  return (html + escape(text.slice(offset))).replace(/&lt;br&gt;/g, '<br>');
}

// Turn a Markdown table into HTML
function renderTable(lines, text) {
  const [header, divider, ...rows] = lines;
  const cells     = line => line.trim().replace(/^\||\|$/g, '').split('|').map(cell => cell.trim());
  const alignment = cells(divider).map(marker =>
    !marker.endsWith(':') ? '' : marker.startsWith(':') ? ' class="align-center"' : ' class="align-right"');
  const row = (line, tag) => '<tr>' + cells(line).map((cell, i) =>
    '<' + tag + (alignment[i] ?? '') + '>' + text(cell) + '</' + tag + '>').join('') + '</tr>';

  return '<div class="table-wrap"><table><thead>' + row(header, 'th') + '</thead><tbody>' +
    rows.map(line => row(line, 'td')).join('') + '</tbody></table></div>';
}

// Turn a Markdown list of one or two levels into HTML
function renderList(lines, text) {
  const items = [];
  for (const line of lines) {
    const [, indent, body] = line.match(/^(\s*)- (.*)$/);
    if (indent && items.length) items.at(-1).children.push(body);
    else items.push({ body, children: [] });
  }
  return '<ul>' + items.map(({ body, children }) =>
    '<li>' + text(body) + (children.length ? '<ul>' + children.map(child => '<li>' + text(child) + '</li>').join('') + '</ul>' : '') +
    '</li>').join('') + '</ul>';
}

// Turn Markdown into HTML, with a section of the page for every ## heading
function renderMarkdown(source, docs, base) {
  const lines  = source.trim().split('\n');
  const text   = value => inline(value, docs, base);
  const isList = line => /^\s*- /.test(line ?? '');
  const starts = line => /^(```|#{2,3} |\||\s*- )/.test(line);
  const sections = [{ title: '', html: '' }];
  let i = 0;

  // Take the lines from the current one for as long as the test holds
  function take(test) {
    const from = i;
    while (i < lines.length && test(lines[i])) i++;
    return lines.slice(from, i);
  }

  while (i < lines.length) {
    const line = lines[i];
    const section = sections.at(-1);
    if (!line.trim()) {
      i++;
    } else if (line.startsWith('```')) {
      i++;
      const code = take(next => !next.startsWith('```')).join('\n');
      i++;
      section.html += '<div class="code-block"><pre tabindex="0"><code class="language-' + (line.slice(3).trim() || 'text') + '">' +
        escape(code) + '</code></pre></div>';
    } else if (line.startsWith('## ')) {
      sections.push({ title: line.slice(3).trim(), html: '' });
      i++;
    } else if (line.startsWith('### ')) {
      section.html += '<h3>' + text(line.slice(4).trim()) + '</h3>';
      i++;
    } else if (line.startsWith('|')) {
      section.html += renderTable(take(next => next.startsWith('|')), text);
    } else if (isList(line)) {
      section.html += renderList(take((next) => isList(next) || (!next.trim() && isList(lines[i + 1]))).filter(isList), text);
    } else {
      i++;
      section.html += '<p>' + text([line, ...take(next => next.trim() && !starts(next))].join('\n')) + '</p>';
    }
  }

  return sections.filter(({ title, html }) => title || html).map(({ title, html }) =>
    '<section class="doc-section"' + (title ? ' id="' + slug(title) + '"><h2>' + escape(title) + '</h2>' : '>') +
    html + '</section>').join('\n');
}

// Return the text under a ## heading of a Markdown file, without the heading
function chapter(source, title) {
  const start = source.indexOf('\n## ' + title + '\n');
  if (start < 0) throw Error('README.md has no chapter ' + title);
  const from = start + title.length + 5;
  const end  = source.indexOf('\n## ', from);
  return source.slice(from, end < 0 ? undefined : end).trim();
}

// Return the whole HTML page around content; route is the address of the page, without .html
function page(route, title, content, docs, options = {}) {
  const base   = '../'.repeat(route.split('/').length - 1);
  const active = options.active ?? route;
  const copyright = docs.readme.match(/Copyright \(c\) ([^\n]+)/)?.[1] ?? projectName;
  const sidebarLink = ({ url, title }) =>
    '<a class="sidebar-link' + (active === url ? ' active' : '') + '" href="' + base + url + '"' +
      (active === url ? ' aria-current="page"' : '') + '>' + escape(title) + '</a>';
  const links = list => list.map(sidebarLink).join('\n          ');

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="${escape(options.description ?? title + ' in the documentation of Spatia, a language model written from scratch in C.')}">
  <meta name="color-scheme" content="light">
  <title>${title === siteTitle ? siteTitle : escape(title) + ' · ' + siteTitle}</title>
  <link rel="icon" href="${base + logo}" type="image/svg+xml">
  <link rel="preload" href="${base + interFont}" as="font" type="font/woff2" crossorigin>
  <link rel="stylesheet" href="${base}assets/css/site.css">
  <script src="${base}assets/js/syntax.js" defer></script>
  <script src="${base}assets/js/site.js" defer></script>
</head>
<body data-base="${base}">
  <a class="skip-link" href="#main-content">Skip to content</a>
  <header class="site-header">
    <button class="menu-button" type="button" aria-label="Open navigation" aria-controls="site-navigation" aria-expanded="false">☰</button>
    <div class="header-actions">
      <button class="search-trigger" type="button" aria-label="Search documentation" aria-haspopup="dialog">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 4 4"/></svg>
        <span>Search documentation</span><kbd>Ctrl+K</kbd>
      </button>
      <a class="github-link" href="${github}" aria-label="${projectName} on GitHub">
        <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 .9A11.1 11.1 0 0 0 8.5 22.5c.6.1.8-.2.8-.5v-2c-3.4.7-4.1-1.4-4.1-1.4-.6-1.4-1.4-1.8-1.4-1.8-1.1-.7.1-.7.1-.7 1.2.1 1.8 1.2 1.8 1.2 1.1 1.8 2.8 1.3 3.6 1 .1-.8.4-1.3.8-1.6-2.7-.3-5.6-1.4-5.6-6.1 0-1.3.5-2.4 1.2-3.3-.1-.3-.5-1.6.2-3.3 0 0 1-.3 3.4 1.3a11.8 11.8 0 0 1 6.2 0C18 3.7 19 4 19 4c.7 1.7.3 3 .2 3.3.8.9 1.2 2 1.2 3.3 0 4.7-2.9 5.8-5.6 6.1.4.4.8 1.1.8 2.2V22c0 .3.2.6.8.5A11.1 11.1 0 0 0 12 .9Z"/></svg>
      </a>
    </div>
  </header>
  <div class="site-layout">
    <aside class="sidebar" id="site-navigation">
      <div class="sidebar-top"><button class="close-menu" type="button" aria-label="Close navigation">×</button></div>
      <nav aria-label="Table of contents">
        ${links([{ url: 'index', title: 'Home' }, { url: functionsUrl, title: 'Functions' }])}
        <div class="sidebar-collection">
          ${links(referenceNavigation)}
        </div>
        <div class="sidebar-collection">${links([{ url: trainingUrl, title: 'Training' }])}</div>
        <div class="sidebar-collection">${links([{ url: sourcesUrl, title: 'Sources' }])}</div>
        <div class="sidebar-collection">${links([{ url: buildingUrl, title: 'Building' }])}</div>
      </nav>
    </aside>
    <main id="main-content" class="main-content${options.overview ? ' overview' : ''}" tabindex="-1">
      ${content}
      <footer class="site-footer">
        <span>Copyright © ${escape(copyright)}</span>
        <span>Created by the Spatia-AI community.</span>
      </footer>
    </main>
  </div>
  <div class="menu-backdrop" hidden></div>
  <dialog class="search-dialog" aria-labelledby="search-label">
    <div class="search-input-row">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 4 4"/></svg>
      <label class="sr-only" for="doc-search" id="search-label">Search documentation</label>
      <input id="doc-search" type="search" placeholder="Function name or part of a description…" autocomplete="off" spellcheck="false" autofocus>
      <button class="close-search" type="button" aria-label="Close search">Esc</button>
    </div>
    <p class="search-status" role="status" aria-live="polite"></p>
    <div class="search-results" id="search-results"></div>
  </dialog>
  <div class="toast" role="status" aria-live="polite"></div>
</body>
</html>
`;
}

function heading(title, lead = '') {
  return '<header class="page-heading"><h1>' + escape(title) + '</h1>' + (lead ? '<p>' + escape(lead) + '</p>' : '') + '</header>';
}

function codeBlock(code, title, id, language = 'c') {
  return `<div class="code-block">
    <div class="code-toolbar">${title ? `<span>${escape(title)}</span>` : ''}
      <button type="button" class="copy-button" data-copy="${id}" aria-label="Copy code" title="Copy code">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></svg>
      </button>
    </div>
    <pre tabindex="0"><code id="${id}" class="language-${language}">${escape(code)}</code></pre>
  </div>`;
}

// List functions as rows with a link, a name and a short description
function functionRows(functions) {
  return '<div class="signature-list">' + functions.map(({ name, summary, url }) =>
    `<a class="entry-row" href="${path.posix.basename(url)}"><div><h3>${name}</h3><p>${escape(summary)}</p></div></a>`).join('\n') + '</div>';
}

function homePage(docs) {
  return page('index', siteTitle, read('docs/content/overview/index.html'), docs,
    { overview: true, description: 'Documentation for the Spatia library, a language model written from scratch in C.' });
}

function buildingPage(docs) {
  return page(buildingUrl, 'Building', heading('Building') + renderMarkdown(chapter(docs.readme, 'Building'), docs, ''), docs);
}

function trainingPage(docs) {
  const body = docs.tools.replace(/^# [^\n]+\n/, '');
  return page(trainingUrl, 'Training', heading('Training') + renderMarkdown(body, docs, ''), docs);
}

// Show the README from its beginning to the chapter Building
function sourcesPage(docs) {
  const end = docs.readme.indexOf('\n## Building\n');
  if (end < 0) throw Error('README.md has no chapter Building');
  const body = docs.readme.slice(0, end).replace(/^# /, '## ');
  return page(sourcesUrl, 'Sources', heading('Sources') +
    '<div class="works">' + renderMarkdown(body, docs, '') + '</div>', docs);
}

function functionsPage(docs) {
  const sections = groups.map(group =>
    `<section class="doc-section"><h2><a href="${group.slug}">${escape(group.title)}</a></h2>` +
    functionRows(docs.functions.filter(entry => entry.group === group)) + '</section>');
  return page(functionsUrl, 'Functions',
    heading('Functions') + sections.join('\n'), docs);
}

function groupPage(group, docs) {
  return page(group.url, group.title,
    heading(group.title) + functionRows(docs.functions.filter(entry => entry.group === group)), docs);
}

function typesPage(docs) {
  const constants = [...docs.header.matchAll(/^#define (?:BN_\w+|REAL|SPATIA_VERSION) .+$/gm)].map(([line]) => line).join('\n');
  const blocks = kind => docs.types.filter(type => type.kind === kind).map(({ name, code }) =>
    `<div class="type-block" id="${name}">${codeBlock(code, name, 'code-' + name)}</div>`).join('\n');
  const section = (title, body) => `<section class="doc-section" id="${slug(title)}"><h2>${title}</h2>${body}</section>`;

  return page(typesUrl, 'Types',
    heading('Types', 'Common declarations used by the functions in this reference.') +
      section('Numbers', blocks('number')) +
      section('Structures', blocks('structure')) +
      section('Opaque structures', blocks('opaque')) +
      section('Functions given by a program', blocks('callback')) +
      section('Constants', codeBlock(constants, 'spatia.h', 'code-constants')), docs);
}

// Turn lines such as `name` - description into a list of arguments
function renderArguments(value, text) {
  const items = [...value.matchAll(/^\s*`([^`]+)`\s*-\s*([\s\S]*?)(?=^\s*`[^`]+`\s*-|$(?![\s\S]))/gm)];
  return '<dl class="argument-list">' + items.map(([, name, description]) => `<div class="argument-item">
      <dt class="argument-name"><code>${escape(name)}</code></dt>
      <dd class="argument-description"><span class="argument-dash" aria-hidden="true">-</span><div><p>${text(description.trim())}</p></div></dd>
    </div>`).join('') + '</dl>';
}

function relatedLinks(names, docs) {
  return '<div class="related-links">' + names.map(name => {
    const url = docs.targets.get(name);
    if (!url) throw Error('The documentation points to ' + name + ', which ' + headerFile + ' does not declare');
    return '<a href="' + path.posix.basename(url) + '">' + name + '</a>';
  }).join('') + '</div>';
}

// Show one function; the buttons lead to the previous and the next one of its group
function functionPage(entry, docs) {
  const { name, summary, signature, group, sections } = entry;
  const peers = docs.functions.filter(peer => peer.group === group);
  const index = peers.indexOf(entry);
  const other = new Map([...docs.targets].filter(([target]) => target !== name));
  const text  = value => inline(value, { ...docs, targets: other }, '../');
  const prose = value => value.split(/\n\s*\n/).map(block => '<p>' + text(block) + '</p>').join('');
  const names = value => value.split(',').map(item => item.trim()).filter(Boolean);
  const button = (peer, rel, label) => peer
    ? `<a class="entry-nav-button" rel="${rel}" href="${peer.name}" title="${peer.name}">${label}</a>`
    : `<button class="entry-nav-button" type="button" disabled>${label}</button>`;

  const parts = [
    ['syntax', 'Syntax', codeBlock(signature, null, 'code-syntax')],
    ['arguments', 'Arguments', sections.get('ARGUMENTS') && renderArguments(sections.get('ARGUMENTS'), text)],
    ['returns', 'Return value', sections.get('RETURNS') && prose(sections.get('RETURNS'))],
    ['description', 'Description', sections.get('DESCRIPTION') && prose(sections.get('DESCRIPTION'))],
    ['notes', 'Notes', sections.get('NOTES') && prose(sections.get('NOTES'))],
    ['example', 'Example', sections.get('EXAMPLES') && codeBlock(sections.get('EXAMPLES'), name + '.c', 'code-example')],
    ['output', 'Output', sections.get('OUTPUT') &&
      '<div class="code-block output-block"><pre tabindex="0"><code>' + escape(sections.get('OUTPUT')) + '</code></pre></div>'],
    ['see-also', 'See also', sections.get('SEEALSO') && relatedLinks(names(sections.get('SEEALSO')), docs)],
  ];
  const top = `<header class="page-heading doc-heading">
    <div class="doc-heading-copy">
      <a class="eyebrow" href="${group.slug}">${escape(group.title)}</a>
      <h1>${name}</h1>
      <p>${escape(summary)}</p>
    </div>
    <nav class="entry-navigation" aria-label="Navigate between entries">${button(peers[index - 1], 'prev', 'Previous entry')}${button(peers[index + 1], 'next', 'Next entry')}</nav>
  </header>`;

  return page(entry.url, name, top + parts.filter(([, , body]) => body).map(([id, title, body]) =>
    `<section class="doc-section" id="${id}"><h2>${title}</h2>${body}</section>`).join('\n'),
    docs, { active: group.url, description: summary });
}

const assets = new Map([
  [logo, ['docs/logo-spatia/logo-spatia.svg', 'image/svg+xml']],
  [interFont, ['docs/' + interFont, 'font/woff2']],
  ['assets/fonts/Inter-OFL.txt', ['docs/assets/fonts/Inter-OFL.txt', 'text/plain']],
  ['assets/css/site.css', ['docs/assets/css/site.css', 'text/css']],
  ['assets/js/site.js', ['docs/assets/js/site.js', 'text/javascript']],
  ['assets/js/syntax.js', ['docs/assets/js/syntax.js', 'text/javascript']],
]);

// Return every address of the site with the function that makes its content
function siteRoutes(docs) {
  const html = make => () => ['text/html', make(docs)];
  return new Map([
    ['index', html(homePage)],
    [buildingUrl, html(buildingPage)],
    [trainingUrl, html(trainingPage)],
    [sourcesUrl, html(sourcesPage)],
    [functionsUrl, html(functionsPage)],
    [typesUrl, html(typesPage)],
    ...groups.map(group => [group.url, html(() => groupPage(group, docs))]),
    ...docs.functions.map(entry => [entry.url, html(() => functionPage(entry, docs))]),
    ['catalog.json', () => ['application/json',
      JSON.stringify({ documents: docs.functions.map(({ name, summary, url }) => ({ name, summary, url })) })]],
    ...[...assets].map(([route, [file, type]]) => [route, () => [type, fs.readFileSync(path.join(project, file))]]),
  ]);
}

// Serve the site on this computer only
function createDocServer() {
  return http.createServer((req, res) => {
    const send = (status, type, body) => {
      res.writeHead(status, { 'Content-Type': type === 'font/woff2' ? type : type + '; charset=utf-8', 'Cache-Control': 'no-store' });
      res.end(req.method === 'HEAD' ? undefined : body);
    };
    if (req.method !== 'GET' && req.method !== 'HEAD') return send(405, 'text/plain', 'Method not allowed');

    let route;
    try {
      route = decodeURIComponent(new URL(req.url, 'http://localhost').pathname.slice(1)).replace(/\.html$/, '');
    } catch {
      return send(400, 'text/plain', 'Invalid URL');
    }

    try {
      if (!route || route.endsWith('/')) route += 'index';
      const make = siteRoutes(loadDocs()).get(route);
      if (make) send(200, ...make());
      else send(404, 'text/plain', 'Page not found.');
    } catch (error) {
      console.error(error.message);
      send(500, 'text/plain', error.message);
    }
  });
}

// Write the whole site to a directory and return the number of files
function exportSite(directory) {
  const routes = siteRoutes(loadDocs());
  for (const [route, make] of routes) {
    const [type, body] = make();
    const file = path.join(directory, type === 'text/html' ? route + '.html' : route);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, body);
  }
  return routes.size;
}

// Run as build-doc.cjs [port] for the preview or build-doc.cjs --out [directory] for the files
if (require.main === module) {
  const out = process.argv.indexOf('--out');
  if (out > 1) {
    const directory = path.resolve(process.argv[out + 1] ?? path.join(site, '_site'));
    console.log(projectName + ': ' + exportSite(directory) + ' files in ' + directory);
  } else {
    const server = createDocServer();
    server.on('error', error => {
      console.error(error.message);
      process.exitCode = 1;
    });
    server.listen(Number(process.argv[2] ?? 3000), '127.0.0.1', () => {
      console.log(projectName + ': http://127.0.0.1:' + server.address().port + '/');
    });
  }
}

module.exports = { createDocServer, exportSite };
