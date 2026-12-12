
"use strict";

// ==========================================
// RAG INSIGHT — COMPLETE DASHBOARD ENGINE
// Developed by Ahmad Muntaja Zubair
// AgenticX — Internship Project 02
// ==========================================

let report = null;
let charts = {};
let toastTimer;
let comparisonReports = null;

const $ = id => document.getElementById(id);


// ==========================================
// NOTIFICATIONS
// ==========================================

function showToast(message) {

    const toast = $("toast");

    toast.textContent = message;

    toast.classList.add("show");

    clearTimeout(toastTimer);

    toastTimer = setTimeout(() => {

        toast.classList.remove("show");

    }, 3500);

}


// ==========================================
// FORMATTING UTILITIES
// ==========================================

function percentage(value) {

    if (!Number.isFinite(value)) {

        return "N/A";

    }

    return (value * 100).toFixed(1) + "%";

}


function seconds(value) {

    if (!Number.isFinite(value)) {

        return "N/A";

    }

    return value.toFixed(2) + "s";

}


function setText(id, value) {

    const element = $(id);

    if (element) {

        element.textContent = value ?? "N/A";

    }

}


function setProgress(id, value) {

    const safeValue = Number.isFinite(value)

        ? Math.max(0, Math.min(1, value))

        : 0;

    if ($(id)) {

        $(id).style.width = `${safeValue * 100}%`;

    }

}


function percentNumber(value) {

    return Number.isFinite(value)

        ? value * 100

        : null;

}


// ==========================================
// REPORT VALIDATION
// ==========================================

function validateReport(data) {

    if (

        !data ||

        !data.metrics ||

        typeof data.metrics !== "object" ||

        !Array.isArray(data.results)

    ) {

        throw new Error("Invalid evaluation report.");

    }

    if (

        data.results.some(row =>

            !row ||

            typeof row.question !== "string" ||

            typeof row.passed !== "boolean"

        )

    ) {

        throw new Error("Invalid evaluation result rows.");

    }

    return data;

}


// ==========================================
// LOAD DEFAULT REPORT
// ==========================================

async function loadReport() {

    const status = $("systemStatus");

    status.className = "system-status";

    status.textContent = "Loading report...";

    $("refreshBtn").disabled = true;

    try {

        const response = await fetch(

            "./assets/evaluation_report.json",

            { cache: "no-store" }

        );

        if (!response.ok) {

            throw new Error(

                `Report unavailable (${response.status})`

            );

        }

        const data = await response.json();

        report = validateReport(data);

        renderDashboard();

        status.className = "system-status ready";

        status.textContent = "Report loaded";

        showToast("Evaluation report loaded successfully.");

    } catch (error) {

        console.error(error);

        status.className = "system-status error";

        status.textContent = report

            ? "Refresh failed — previous report retained"

            : "Report unavailable";

        showToast(

            "Could not load report. Run evaluation or import JSON."

        );

    } finally {

        $("refreshBtn").disabled = false;

        updateExportButtons();

    }

}


// ==========================================
// IMPORT JSON REPORT
// ==========================================

$("importBtn").addEventListener("click", () => {

    $("reportInput").click();

});


$("reportInput").addEventListener("change", async event => {

    const file = event.target.files[0];

    if (!file) return;

    try {

        const content = await file.text();

        const data = JSON.parse(content);

        report = validateReport(data);

        renderDashboard();

        $("systemStatus").className = "system-status ready";

        $("systemStatus").textContent = "Imported report";

        showToast("Report imported successfully.");

    } catch (error) {

        console.error(error);

        showToast("Invalid JSON evaluation report.");

    } finally {

        event.target.value = "";

    }

});


// ==========================================
// DASHBOARD METRICS
// ==========================================

function renderDashboard() {

    if (!report) return;

    const metrics = report.metrics;

    setText(

        "totalQuestions",

        metrics.total_questions

    );

    setText(

        "passRate",

        percentage(metrics.overall_pass_rate)

    );

    setText(

        "accuracy",

        percentage(metrics.answer_keyword_accuracy)

    );

    setText(

        "recall",

        percentage(metrics.retrieval_recall)

    );

    setText(

        "citationAccuracy",

        percentage(metrics.citation_accuracy)

    );

    setText(

        "latency",

        seconds(metrics.average_latency_seconds)

    );

    setText(

        "f1Score",

        percentage(metrics.retrieval_f1)

    );

    setText(

        "abstention",

        percentage(metrics.abstention_rate)

    );


    // PROGRESS BARS

    setProgress(

        "passProgress",

        metrics.overall_pass_rate

    );

    setProgress(

        "accuracyProgress",

        metrics.answer_keyword_accuracy

    );

    setProgress(

        "recallProgress",

        metrics.retrieval_recall

    );

    setProgress(

        "citationProgress",

        metrics.citation_accuracy

    );

    setProgress(

        "f1Progress",

        metrics.retrieval_f1

    );

    setProgress(

        "abstentionProgress",

        metrics.abstention_rate

    );


    // MODEL INFORMATION

    setText(

        "generationModel",

        report.generation_model

    );

    setText(

        "embeddingModel",

        report.embedding_model

    );

    setText(

        "evaluationTarget",

        "Evaluated system: " +

        (report.evaluated_system || "Unknown") +

        " | Target: " +

        (report.evaluation_target || "Not specified")

    );


    // REPORT DATE

    const date = new Date(report.generated_at);

    setText(

        "reportDate",

        Number.isNaN(date.getTime())

            ? "Date unavailable"

            : "Evaluated: " + date.toLocaleString()

    );


    populateCategories();

    renderResults();

    renderCharts();

    updateExportButtons();

}


// ==========================================
// CHART CONFIGURATION
// ==========================================

function chartColors() {

    const style = getComputedStyle(document.body);

    return {

        text: style.getPropertyValue("--muted").trim(),

        grid: style.getPropertyValue("--border").trim(),

        panel: style.getPropertyValue("--panel").trim()

    };

}


function createChart(id, configuration) {

    if (typeof Chart === "undefined" || !$(id)) {

        return;

    }

    if (charts[id]) {

        charts[id].destroy();

    }

    charts[id] = new Chart(

        $(id),

        configuration

    );

}


function baseOptions() {

    const colors = chartColors();

    return {

        responsive: true,

        maintainAspectRatio: false,

        plugins: {

            legend: {

                labels: {

                    color: colors.text,

                    font: {

                        family: "Inter",

                        size: 11

                    }

                }

            }

        }

    };

}


function percentageAxis() {

    const colors = chartColors();

    return {

        beginAtZero: true,

        max: 100,

        ticks: {

            color: colors.text,

            callback: value => value + "%"

        },

        grid: {

            color: colors.grid

        }

    };

}


function categoryAxis() {

    const colors = chartColors();

    return {

        ticks: {

            color: colors.text

        },

        grid: {

            display: false

        }

    };

}


// ==========================================
// PERFORMANCE ANALYTICS
// ==========================================

function renderCharts() {

    if (!report) return;

    if (typeof Chart === "undefined") {

        showToast("Chart.js could not load.");

        return;

    }

    const m = report.metrics;

    const colors = chartColors();


    // PERFORMANCE BAR CHART

    createChart("performanceChart", {

        type: "bar",

        data: {

            labels: [

                "Keywords",

                "Precision",

                "Recall",

                "F1",

                "Citations",

                "Abstention"

            ],

            datasets: [{

                label: "Performance (%)",

                data: [

                    percentNumber(m.answer_keyword_accuracy),

                    percentNumber(m.retrieval_precision),

                    percentNumber(m.retrieval_recall),

                    percentNumber(m.retrieval_f1),

                    percentNumber(m.citation_accuracy),

                    percentNumber(m.abstention_rate)

                ],

                backgroundColor: [

                    "#8b5cf6",

                    "#6366f1",

                    "#38bdf8",

                    "#22d3ee",

                    "#34d399",

                    "#a78bfa"

                ],

                borderRadius: 7,

                maxBarThickness: 45

            }]

        },

        options: {

            ...baseOptions(),

            scales: {

                y: percentageAxis(),

                x: categoryAxis()

            }

        }

    });


    // PASS / FAIL DISTRIBUTION

    const passed = report.results.filter(

        row => row.passed

    ).length;

    const failed = report.results.length - passed;


    createChart("distributionChart", {

        type: "doughnut",

        data: {

            labels: ["Passed", "Failed"],

            datasets: [{

                data: [passed, failed],

                backgroundColor: [

                    "#34d399",

                    "#fb7185"

                ],

                borderColor: colors.panel,

                borderWidth: 5,

                hoverOffset: 8

            }]

        },

        options: {

            ...baseOptions(),

            cutout: "72%"

        }

    });


    // RESPONSE LATENCY

    createChart("latencyChart", {

        type: "line",

        data: {

            labels: report.results.map(

                row => `Q${row.id}`

            ),

            datasets: [{

                label: "Response time (seconds)",

                data: report.results.map(

                    row => row.latency_seconds ?? null

                ),

                borderColor: "#8b5cf6",

                backgroundColor: "#8b5cf622",

                fill: true,

                tension: 0.3,

                pointRadius: 4,

                pointBackgroundColor: "#a78bfa",

                borderWidth: 2

            }]

        },

        options: {

            ...baseOptions(),

            scales: {

                x: categoryAxis(),

                y: {

                    beginAtZero: true,

                    ticks: {

                        color: colors.text,

                        callback: value => value + "s"

                    },

                    grid: {

                        color: colors.grid

                    }

                }

            }

        }

    });


    // CATEGORY PERFORMANCE

    const categories = new Map();

    report.results.forEach(row => {

        const category = row.category || "Uncategorized";

        if (!categories.has(category)) {

            categories.set(category, {

                total: 0,

                passed: 0

            });

        }

        const group = categories.get(category);

        group.total++;

        if (row.passed) {

            group.passed++;

        }

    });


    createChart("categoryChart", {

        type: "bar",

        data: {

            labels: [...categories.keys()],

            datasets: [{

                label: "Category pass rate (%)",

                data: [...categories.values()].map(

                    group => group.passed / group.total * 100

                ),

                backgroundColor: "#6366f1",

                borderRadius: 7,

                maxBarThickness: 65

            }]

        },

        options: {

            ...baseOptions(),

            scales: {

                x: categoryAxis(),

                y: percentageAxis()

            }

        }

    });

}


// ==========================================
// CATEGORY FILTER
// ==========================================

function populateCategories() {

    const select = $("categoryFilter");

    const previousValue = select.value;

    select.replaceChildren();

    const allOption = document.createElement("option");

    allOption.value = "all";

    allOption.textContent = "All Categories";

    select.appendChild(allOption);


    const categories = new Set(

        report.results.map(

            row => row.category || "Uncategorized"

        )

    );


    categories.forEach(category => {

        const option = document.createElement("option");

        option.value = category;

        option.textContent = category;

        select.appendChild(option);

    });


    if (categories.has(previousValue)) {

        select.value = previousValue;

    }

}


// ==========================================
// TABLE UTILITIES
// ==========================================

function appendCell(row, value) {

    const cell = document.createElement("td");

    cell.textContent = value ?? "N/A";

    row.appendChild(cell);

    return cell;

}


// ==========================================
// EVALUATION RESULTS TABLE
// ==========================================

function renderResults() {

    if (!report) return;

    const search = $("searchInput")

        .value.toLowerCase().trim();

    const category = $("categoryFilter").value;

    const status = $("statusFilter").value;


    const filtered = report.results.filter(row => {

        const rowCategory =

            row.category || "Uncategorized";


        const matchesSearch =

            row.question.toLowerCase().includes(search) ||

            String(row.generated_answer || "")

                .toLowerCase().includes(search);


        const matchesCategory =

            category === "all" ||

            rowCategory === category;


        const matchesStatus =

            status === "all" ||

            (status === "pass" && row.passed) ||

            (status === "fail" && !row.passed);


        return matchesSearch &&

               matchesCategory &&

               matchesStatus;

    });


    const body = $("resultsBody");

    body.replaceChildren();


    setText(

        "resultCount",

        `${filtered.length} of ${report.results.length} results`

    );


    if (!filtered.length) {

        const row = document.createElement("tr");

        const cell = appendCell(

            row,

            "No matching results found."

        );

        cell.colSpan = 8;

        body.appendChild(row);

        return;

    }


    filtered.forEach(result => {

        const row = document.createElement("tr");

        appendCell(row, `#${result.id}`);

        appendCell(row, result.question);

        appendCell(

            row,

            result.category || "Uncategorized"

        );

        appendCell(

            row,

            percentage(result.keyword_accuracy)

        );

        appendCell(

            row,

            percentage(result.citation_accuracy)

        );

        appendCell(

            row,

            seconds(result.latency_seconds)

        );


        // STATUS BADGE

        const statusCell = document.createElement("td");

        const badge = document.createElement("span");

        badge.className = result.passed

            ? "result-badge pass"

            : "result-badge fail";

        badge.textContent = result.passed

            ? "PASS"

            : "FAIL";

        statusCell.appendChild(badge);

        row.appendChild(statusCell);


        // DETAILS BUTTON

        const actionCell = document.createElement("td");

        const button = document.createElement("button");

        button.className = "detail-btn";

        button.textContent = "View";

        button.addEventListener("click", () => {

            openDetails(result);

        });

        actionCell.appendChild(button);

        row.appendChild(actionCell);

        body.appendChild(row);

    });

}


// ==========================================
// DETAILS MODAL
// ==========================================

function detailBlock(title, content) {

    const block = document.createElement("div");

    block.className = "detail-block";

    const heading = document.createElement("h4");

    heading.textContent = title;

    const paragraph = document.createElement("p");

    paragraph.textContent = content ?? "N/A";

    block.append(heading, paragraph);

    return block;

}


function sourceList(value) {

    return Array.isArray(value) && value.length

        ? value.join(", ")

        : "None";

}


function openDetails(result) {

    const container = $("modalContent");

    container.replaceChildren();


    const details = [

        ["Question", result.question],

        ["Category", result.category],

        ["Expected Answer", result.expected_answer],

        ["Generated Answer", result.generated_answer],

        ["Answerable",

            result.answerable ? "Yes" : "No"],

        ["Expected Sources",

            sourceList(result.expected_sources)],

        ["Retrieved Sources",

            sourceList(result.retrieved_sources)],

        ["Cited Sources",

            sourceList(result.cited_sources)],

        ["Keyword Accuracy",

            percentage(result.keyword_accuracy)],

        ["Retrieval Precision",

            percentage(result.retrieval_precision)],

        ["Retrieval Recall",

            percentage(result.retrieval_recall)],

        ["Retrieval F1",

            percentage(result.retrieval_f1)],

        ["Citation Accuracy",

            percentage(result.citation_accuracy)],

        ["Citation Precision",

            percentage(result.citation_precision)],

        ["Abstained",

            result.abstained ? "Yes" : "No"],

        ["Unsupported Answer Risk",

            result.unsupported_answer_risk ? "Yes" : "No"],

        ["Response Latency",

            seconds(result.latency_seconds)],

        ["Final Result",

            result.passed ? "PASS" : "FAIL"]

    ];


    details.forEach(([title, content]) => {

        container.appendChild(

            detailBlock(title, content)

        );

    });


    if (Array.isArray(result.citations)) {

        result.citations.forEach(citation => {

            const page = citation.page

                ? ` | Page ${citation.page}`

                : "";

            container.appendChild(

                detailBlock(

                    `Citation: ${citation.source}${page}`,

                    citation.passage

                )

            );

        });

    }


    $("detailModal").showModal();

}


$("closeModal").addEventListener("click", () => {

    $("detailModal").close();

});


// ==========================================
// FILE DOWNLOAD ENGINE
// ==========================================

function downloadFile(content, filename, type) {

    const blob = new Blob(

        [content],

        { type }

    );

    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;

    link.download = filename;

    document.body.appendChild(link);

    link.click();

    link.remove();

    setTimeout(() => {

        URL.revokeObjectURL(url);

    }, 1000);

}


function updateExportButtons() {

    $("downloadJson").disabled = !report;

    $("downloadCsv").disabled = !report;

}


function reportFilename(extension) {

    const model = String(

        report.generation_model || "evaluation"

    ).replace(/[^a-zA-Z0-9_-]/g, "_");

    const timestamp = new Date()

        .toISOString()

        .replace(/[:.]/g, "-");

    return `rag_insight_${model}_${timestamp}.${extension}`;

}


// ==========================================
// JSON EXPORT
// ==========================================

$("downloadJson").addEventListener("click", () => {

    if (!report) return;

    downloadFile(

        JSON.stringify(report, null, 4),

        reportFilename("json"),

        "application/json"

    );

    showToast("JSON report exported.");

});


// ==========================================
// CSV EXPORT
// ==========================================

function csvEscape(value) {

    let text = String(value ?? "");

    // Prevent spreadsheet formula injection.

    if (/^\s*[=+\-@\t\r]/.test(text)) {

        text = "'" + text;

    }

    return '"' + text.replace(/"/g, '""') + '"';

}


$("downloadCsv").addEventListener("click", () => {

    if (!report) return;


    const fields = [

        "id",

        "category",

        "question",

        "expected_answer",

        "generated_answer",

        "keyword_accuracy",

        "retrieval_precision",

        "retrieval_recall",

        "retrieval_f1",

        "citation_accuracy",

        "citation_precision",

        "abstained",

        "unsupported_answer_risk",

        "latency_seconds",

        "passed"

    ];


    const lines = [

        fields.join(","),

        ...report.results.map(row =>

            fields.map(

                field => csvEscape(row[field])

            ).join(",")

        )

    ];


    downloadFile(

        "\uFEFF" + lines.join("\r\n"),

        reportFilename("csv"),

        "text/csv;charset=utf-8"

    );


    showToast("CSV report exported.");

});


// ==========================================
// LIVE EVALUATION CONNECTION
// ==========================================

window.addEventListener(

    "live-evaluation-complete",

    event => {

        try {

            report = validateReport(event.detail);

            renderDashboard();

            $("systemStatus").className =

                "system-status ready";

            $("systemStatus").textContent =

                "Live evaluation loaded";

            showToast(

                "Live evaluation results displayed."

            );

        } catch (error) {

            showToast(

                "Unable to display live results."

            );

            console.error(error);

        }

    }

);


// ==========================================
// REPORT COMPARISON ENGINE
// ==========================================

async function readComparisonReport(inputId) {

    const file = $(inputId).files[0];

    if (!file) {

        throw new Error("Please select both reports.");

    }

    const content = await file.text();

    return validateReport(JSON.parse(content));

}


const comparisonMetrics = [

    ["Overall Pass Rate", "overall_pass_rate"],

    ["Keyword Accuracy", "answer_keyword_accuracy"],

    ["Retrieval Precision", "retrieval_precision"],

    ["Retrieval Recall", "retrieval_recall"],

    ["Retrieval F1", "retrieval_f1"],

    ["Citation Accuracy", "citation_accuracy"],

    ["Citation Precision", "citation_precision"],

    ["Abstention Rate", "abstention_rate"],

    ["Unsupported Answer Risk", "unsupported_answer_risk_rate"],

    ["Average Latency", "average_latency_seconds"]

];


// ==========================================
// DATASET MATCHING
// ==========================================

function datasetSignature(data) {

    return JSON.stringify(

        data.results.map(row => ({

            question: row.question,

            expected_answer: row.expected_answer,

            answerable: row.answerable,

            sources: [

                ...(row.expected_sources || [])

            ].sort()

        })).sort((a, b) =>

            a.question.localeCompare(b.question)

        )

    );

}


// ==========================================
// COMPARISON CHART
// ==========================================

function renderComparisonChart() {

    if (!comparisonReports) return;

    if (typeof Chart === "undefined") return;

    const { a, b } = comparisonReports;


    const metrics = comparisonMetrics.filter(

        item => item[1] !== "average_latency_seconds"

    );


    createChart("comparisonChart", {

        type: "bar",

        data: {

            labels: metrics.map(item => item[0]),

            datasets: [

                {

                    label: "Report A",

                    data: metrics.map(item =>

                        percentNumber(a.metrics[item[1]])

                    ),

                    backgroundColor: "#8b5cf6",

                    borderRadius: 5

                },

                {

                    label: "Report B",

                    data: metrics.map(item =>

                        percentNumber(b.metrics[item[1]])

                    ),

                    backgroundColor: "#38bdf8",

                    borderRadius: 5

                }

            ]

        },

        options: {

            ...baseOptions(),

            scales: {

                x: categoryAxis(),

                y: percentageAxis()

            }

        }

    });

}


// ==========================================
// COMPARISON TABLE
// ==========================================

function renderComparison(a, b) {

    setText(

        "modelAName",

        a.generation_model || "Report A"

    );

    setText(

        "modelBName",

        b.generation_model || "Report B"

    );


    const sameDataset =

        datasetSignature(a) === datasetSignature(b);


    setText(

        "comparisonNotice",

        sameDataset

            ? "Matching question sets detected. Model, retrieval and runtime differences may still affect results."

            : "Warning: Different question sets detected. Results are descriptive and should not be treated as a controlled benchmark."

    );


    const body = $("comparisonBody");

    body.replaceChildren();


    comparisonMetrics.forEach(([label, key]) => {

        const row = document.createElement("tr");

        const valueA = a.metrics[key];

        const valueB = b.metrics[key];

        const isLatency =

            key === "average_latency_seconds";

        const format = isLatency

            ? seconds

            : percentage;


        appendCell(row, label);

        appendCell(row, format(valueA));

        appendCell(row, format(valueB));


        let difference = "N/A";

        if (

            Number.isFinite(valueA) &&

            Number.isFinite(valueB)

        ) {

            const delta = valueB - valueA;

            const sign = delta > 0 ? "+" : "";

            difference = isLatency

                ? `${sign}${delta.toFixed(2)}s`

                : `${sign}${(delta * 100).toFixed(1)} pp`;

        }

        appendCell(row, difference);

        body.appendChild(row);

    });


    comparisonReports = { a, b };

    renderComparisonChart();

}


// ==========================================
// COMPARISON BUTTON
// ==========================================

if ($("compareBtn")) {

    $("compareBtn").addEventListener("click", async () => {

        $("compareBtn").disabled = true;

        try {

            const a = await readComparisonReport(

                "compareFileA"

            );

            const b = await readComparisonReport(

                "compareFileB"

            );

            renderComparison(a, b);

            showToast("Report comparison completed.");

        } catch (error) {

            showToast(error.message);

            console.error(error);

        } finally {

            $("compareBtn").disabled = false;

        }

    });

}


// ==========================================
// DARK / LIGHT THEME
// ==========================================

function applyTheme(light) {

    document.body.classList.toggle("light", light);

    $("themeBtn").innerHTML = light

        ? '<i class="fa-solid fa-moon"></i>'

        : '<i class="fa-solid fa-sun"></i>';

}


try {

    applyTheme(

        localStorage.getItem("rag-theme") === "light"

    );

} catch {

    applyTheme(false);

}


$("themeBtn").addEventListener("click", () => {

    const light =

        !document.body.classList.contains("light");

    applyTheme(light);


    try {

        localStorage.setItem(

            "rag-theme",

            light ? "light" : "dark"

        );

    } catch {

        // Theme works without local storage.

    }


    renderCharts();

    renderComparisonChart();

});


// ==========================================
// MOBILE NAVIGATION
// ==========================================

$("menuBtn").addEventListener("click", () => {

    $("sidebar").classList.toggle("open");

});


document.querySelectorAll(".nav-link").forEach(link => {

    link.addEventListener("click", () => {

        document.querySelectorAll(".nav-link")

            .forEach(item => {

                item.classList.remove("active");

            });

        link.classList.add("active");

        $("sidebar").classList.remove("open");

    });

});


document.addEventListener("click", event => {

    const sidebar = $("sidebar");

    const menuButton = $("menuBtn");

    if (

        sidebar.classList.contains("open") &&

        !sidebar.contains(event.target) &&

        !menuButton.contains(event.target)

    ) {

        sidebar.classList.remove("open");

    }

});


// ==========================================
// SEARCH AND FILTER EVENTS
// ==========================================

$("searchInput").addEventListener(

    "input",

    renderResults

);


$("categoryFilter").addEventListener(

    "change",

    renderResults

);


$("statusFilter").addEventListener(

    "change",

    renderResults

);


$("refreshBtn").addEventListener(

    "click",

    loadReport

);


// ==========================================
// APPLICATION INITIALIZATION
// ==========================================

updateExportButtons();

loadReport();

console.log(

    "RAG Insight Dashboard initialized successfully."

);

// ==========================================
// END OF SCRIPT
// ==========================================
