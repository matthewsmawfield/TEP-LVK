#!/usr/bin/env node
const chokidar = require('chokidar');
const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');
const { buildStaticSite } = require('./build.js');
const { HTMLToMarkdownConverter } = require('./html-to-markdown.js');

class DevServer {
    constructor() {
        this.isBuilding = false;
        this.buildQueue = false;
        this.liveServerProcess = null;
        this.watcherReady = false;
        this.port = 55522; // Unique port for TEP-LVK (Paper 22)
    }

    async killPort() {
        try {
            const { execSync } = require('child_process');
            const cmd = `lsof -ti :${this.port} | xargs kill -9 2>/dev/null || true`;
            execSync(cmd);
        } catch (e) {
            // Port was free or command failed silently
        }
    }

    async startLiveServer() {
        console.log('🚀 Starting live server...');
        if (this.liveServerProcess) this.liveServerProcess.kill();
        this.liveServerProcess = spawn('python3', [
            '-m', 'http.server', String(this.port), '--bind', 'localhost', '--directory', 'dist'
        ], { stdio: 'pipe', cwd: __dirname });
        this.liveServerProcess.stdout.on('data', d => console.log('📡 ' + d.toString().trim()));
        this.liveServerProcess.stderr.on('data', d => console.error('📡 ' + d.toString().trim()));
    }

    async build() {
        if (this.isBuilding) { this.buildQueue = true; return; }
        this.isBuilding = true;
        console.log('\n🔄 Rebuilding site...');
        try {
            await buildStaticSite();
            console.log('📝 Generating markdown...');
            const converter = new HTMLToMarkdownConverter();
            await converter.convertSiteToMarkdown();
            console.log('✅ Build & Markdown complete!');
            if (this.buildQueue) {
                this.buildQueue = false;
                setTimeout(() => { this.isBuilding = false; this.build(); }, 100);
                return;
            }
        } catch (e) { console.error('❌ Build failed:', e.message); }
        this.isBuilding = false;
        if (this.initialBuildDone) this.schedulePdfBuild();
        this.initialBuildDone = true;
    }

    schedulePdfBuild() {
        if (this.pdfDebounceTimer) clearTimeout(this.pdfDebounceTimer);
        this.pdfDebounceTimer = setTimeout(() => this.buildPdf(), 1500);
    }

    buildPdf() {
        if (this.isBuildingPdf) { this.pdfBuildQueue = true; return; }
        const pdfScript = path.join(__dirname, "..", "scripts", "generate_site_pdf.py");
        if (!fs.existsSync(pdfScript)) return;
        this.isBuildingPdf = true;
        console.log("📄 Regenerating PDF and syncing to manuscripts/pdfs/...");
        const { spawn } = require("child_process");
        const proc = spawn("python3", [pdfScript, "--skip-build"], {
            cwd: path.join(__dirname, ".."),
            stdio: "inherit"
        });
        proc.on("close", (code) => {
            this.isBuildingPdf = false;
            if (code === 0) {
                console.log("✅ PDF regenerated and synced to manuscripts/pdfs/!");
                if (this.clients) {
                    for (const client of this.clients) client.write("data: reload\n\n");
                }
            }
            if (this.pdfBuildQueue) {
                this.pdfBuildQueue = false;
                this.buildPdf();
            }
        });
    }


    async start() {
        console.log('\n🎯 TEP-LVK Development Server\n');
        await this.killPort();
        const distDir = path.join(__dirname, 'dist');
        if (!fs.existsSync(distDir)) fs.mkdirSync(distDir, { recursive: true });
        await this.build();
        await this.startLiveServer();
        
        const watchTargets = [
            path.join(__dirname, 'components', '*.html'),
            path.join(__dirname, 'index.html'),
            path.join(__dirname, 'manifest.json'),
            path.join(__dirname, 'styles.css'),
            path.join(__dirname, 'public', 'figures', '**', '*')
        ];
        const watcher = chokidar.watch(watchTargets, {
            ignored: [
                path.join(__dirname, 'dist', '**'),
                path.join(__dirname, 'node_modules', '**')
            ],
            persistent: true,
            ignoreInitial: true,
            usePolling: true,
            interval: 750
        });

        watcher.on('change', () => this.build());
        watcher.on('add', () => this.build());
        watcher.on('error', error => console.error('👀 Watcher error:', error.message));
        console.log(`\n🌐 Server running at: http://localhost:${this.port}`);
    }
}

if (require.main === module) { const s = new DevServer(); s.start(); }
module.exports = DevServer;
