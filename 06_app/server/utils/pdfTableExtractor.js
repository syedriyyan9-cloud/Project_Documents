// At the top of the file, keep a variable for the loaded module
let pdfjsLib = null;

async function getPdfjs() {
  if (!pdfjsLib) {
    pdfjsLib = await import("pdfjs-dist/legacy/build/pdf.mjs");
  }
  return pdfjsLib;
}

/**
 * Extract text items with coordinates from a PDF buffer.
 * Returns { pages: [ { width, height, items: [{ str, x, y, width, height }] } ] }
 */
async function extractTextWithCoords(buffer) {
  const pdfjs = await getPdfjs(); // <-- load the ES module
  const uint8 = new Uint8Array(buffer);
  const doc = await pdfjs.getDocument({ data: uint8 }).promise;
  const pages = [];

  for (let i = 1; i <= doc.numPages; i++) {
    const page = await doc.getPage(i);
    const viewport = page.getViewport({ scale: 1.0 });
    const content = await page.getTextContent();

    const items = content.items
      .filter((it) => it.str && it.str.trim().length > 0)
      .map((it) => ({
        str: it.str.trim(),
        x: it.transform[4],
        y: it.transform[5],
        width: it.width || 0,
        height: it.height || 0,
      }));

    pages.push({ width: viewport.width, height: viewport.height, items });
  }

  await doc.destroy();
  return { pages };
}

/**
 * Group items into rows by y-coordinate proximity.
 * Returns array of rows, each row is array of items sorted by x.
 */
function groupIntoRows(items, yTolerance = 3) {
  const sorted = [...items].sort((a, b) => b.y - a.y); // top to bottom
  const rows = [];
  let current = [];
  let currentY = null;

  for (const item of sorted) {
    if (currentY === null || Math.abs(item.y - currentY) <= yTolerance) {
      current.push(item);
      currentY = currentY === null ? item.y : (currentY + item.y) / 2;
    } else {
      if (current.length > 0) rows.push(current.sort((a, b) => a.x - b.x));
      current = [item];
      currentY = item.y;
    }
  }
  if (current.length > 0) rows.push(current.sort((a, b) => a.x - b.x));
  return rows;
}

/**
 * Identify which x-ranges correspond to which column headers.
 * Returns array of { header, x0, x1 } sorted left-to-right.
 */
function findColumnHeaders(rows) {
  const HEADER_KEYWORDS = [
    "result",
    "results",
    "value",
    "values",
    "observation",
    "observed",
    "reference",
    "range",
    "ranges",
    "unit",
    "units",
    "test",
    "parameter",
    "investigation",
    "finding",
  ];

  // Find the row most likely to be the header row
  let bestRow = null;
  let bestScore = 0;

  for (const row of rows) {
    const text = row.map((it) => it.str.toLowerCase()).join(" ");
    let score = 0;
    for (const kw of HEADER_KEYWORDS) {
      if (text.includes(kw)) score++;
    }
    if (score > bestScore && row.length >= 2) {
      bestScore = score;
      bestRow = row;
    }
  }

  if (!bestRow) return [];

  // Each item in the header row defines a column start
  return bestRow.map((item, idx) => ({
    header: item.str.toLowerCase(),
    x0: item.x,
    x1: idx < bestRow.length - 1 ? bestRow[idx + 1].x : Infinity,
  }));
}

/**
 * For a given row of items, find which column each numeric item belongs to.
 * Returns { [header]: value } or null if no numeric found.
 */
function extractRowValues(rowItems, columns) {
  const result = {};
  const numericPattern = /^-?\d+(?:[.,]\d+)?$/;

  for (const item of rowItems) {
    const cleaned = item.str.replace(/[<>=]/g, "").trim();
    if (!numericPattern.test(cleaned)) continue;

    // Find which column this item's x falls into
    for (const col of columns) {
      if (item.x >= col.x0 - 2 && item.x < col.x1) {
        // Prefer "result" column over "reference" column
        if (
          !(col.header in result) ||
          /result|value|observation/.test(col.header)
        ) {
          result[col.header] = parseFloat(cleaned.replace(",", "."));
        }
        break;
      }
    }
  }

  return Object.keys(result).length > 0 ? result : null;
}

/**
 * Main extraction: returns a map of test-name -> result-value.
 * Handles multiple result columns by preferring "Result"/"Value" headers.
 */
async function extractLabResults(buffer) {
  const { pages } = await extractTextWithCoords(buffer);
  const allRows = [];
  for (const page of pages) {
    allRows.push(...groupIntoRows(page.items));
  }

  const columns = findColumnHeaders(allRows);
  if (columns.length === 0) {
    return { error: "Could not identify table columns in PDF" };
  }

  // Determine which column to trust for results
  // Priority: result > value > observation > last numeric column
  const resultCol =
    columns.find((c) => /result|value|observation/.test(c.header)) ||
    columns
      .filter((c) => !/reference|range|unit|test|parameter/.test(c.header))
      .pop() ||
    columns[columns.length - 1];

  const results = {};
  for (const row of allRows) {
    const values = extractRowValues(row, columns);
    if (!values) continue;

    // Get the test name (first item in row, or item before the first numeric)
    const firstNumericIdx = row.findIndex((it) => /^-?\d/.test(it.str.trim()));
    if (firstNumericIdx <= 0) continue;

    const testName = row
      .slice(0, firstNumericIdx)
      .map((it) => it.str)
      .join(" ")
      .trim()
      .toLowerCase();

    if (!testName) continue;

    // Prefer result column, fall back to any value
    const value = values[resultCol.header] ?? Object.values(values)[0];
    if (value !== undefined && !(testName in results)) {
      results[testName] = value;
    }
  }

  return {
    results,
    columns: columns.map((c) => c.header),
    resultColumn: resultCol.header,
  };
}

module.exports = { extractLabResults, extractTextWithCoords, groupIntoRows };
