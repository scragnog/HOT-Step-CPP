// The page root. What the concept puts on <html> and <body> (state classes such as running, kbnav, tier-morph and
// logs-open, the logs height, the tooltip and the drag image) goes here instead, so it stays inside the shell. The
// importer points those call sites at this function (scripts/import-tiers.mjs, IMPORT.md).

export const tiersPage = (): HTMLElement => document.querySelector<HTMLElement>('.tiers-page') ?? document.documentElement;
