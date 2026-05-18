# Traffic Monitoring Dashboard Frontend

React application for visualizing realtime traffic states, congestion alerts, and prediction outputs.

## Main Commands

Install dependencies:

```powershell
npm install
```

Start the development server:

```powershell
npm start
```

Build a production bundle:

```powershell
npm run build
```

## Source Layout

- `src/` - React application source code.
- `src/components/` - reusable dashboard components.
- `public/` - static assets and HTML template.

The frontend expects the backend server to be running and streaming traffic updates through Socket.IO.

If the optional email helper is used, configure SMTP settings using environment variables shown in `.env.example`.
