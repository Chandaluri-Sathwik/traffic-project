import React, { useEffect, useState, useRef, useMemo } from "react";
import { MapContainer, TileLayer, Polyline, Tooltip, useMap } from "react-leaflet"; 
import io, { Socket } from "socket.io-client";
import "leaflet/dist/leaflet.css";
import logo from "../public/IITM.png";
import * as L from 'leaflet';

// ---- Types (Unchanged) ----
interface Route {
  route_id: number;
  name: string;
  coordinates: [number, number][];
}

interface LiveRouteData {
  route_id: number;
  name: string;
  color: "Green" | "Orange" | "Red";
  confirmed_congestion?: boolean;
  potential_congestion?: boolean;
  current_time_min?: number;
  usual_time_min?: number;
  congestion_ratio?: number;
  is_critical_anomaly?:boolean;
  [key: string]: any;
}

// -------------------------------------------------------------
// HELPER COMPONENT (Unchanged)
// -------------------------------------------------------------
interface MapCenteringControlProps {
    selectedRouteId: number | null;
    routes: Route[];
}

function MapCenteringControl({ selectedRouteId, routes }: MapCenteringControlProps) {
    const map = useMap();
    useEffect(() => {
        if (selectedRouteId === null) return;
        const selectedRoute = routes.find(r => r.route_id === selectedRouteId);
        if (selectedRoute) {
            const leafletCoords: L.LatLngTuple[] = selectedRoute.coordinates.map(([lon, lat]) => [lat, lon]);
            if (leafletCoords.length > 0) {
                const bounds = new L.LatLngBounds(leafletCoords);
                const center = bounds.getCenter();
                map.flyTo(center, 17, { duration: 1 });
            }
        }
    }, [selectedRouteId, routes, map]);
    return null;
}

// -------------------------------------------------------------
// ---- Component: TrafficMap ----
// -------------------------------------------------------------
export default function TrafficMap() {
  const socketRef = useRef<Socket | null>(null);
  const [routes, setRoutes] = useState<Route[]>([]);
  const [liveData, setLiveData] = useState<Record<number, LiveRouteData>>({});
  const [showOnlyCongested, setShowOnlyCongested] = useState(false);
  const [selectedRouteId, setSelectedRouteId] = useState<number | null>(null); 
  
  // --- NEW: Pause State ---
  const [isPaused, setIsPaused] = useState(false);
  
  const DARK_MAP_TILE_URL = "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png";
  const TILE_ATTRIBUTION = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>';

  const COLOR_MAP: Record<LiveRouteData['color'], string> = {
    Green: "#4CAF50",
    Orange: "#FF9800",
    Red: "#FF5252",
  };

  const routeGeometries = useMemo(() => {
    return routes.reduce((acc, route) => {
      acc[route.route_id] = route;
      return acc;
    }, {} as Record<number, Route>);
  }, [routes]);

  // --- Compute Alerts (Unchanged) ---
  const { alerts, networkStatus } = useMemo(() => {
    const dataArray = Object.values(liveData).filter(d => d.color);
    const redAlerts: LiveRouteData[] = [];
    const orangeAlerts: LiveRouteData[] = [];

    dataArray.forEach(d => {
      if (d.color === "Red") {
        redAlerts.push(d);
      } else if (d.color === "Orange") {
        orangeAlerts.push(d);
      }
    });

    redAlerts.sort((a, b) => (b.congestion_ratio || 0) - (a.congestion_ratio || 0));
    const alerts = [...redAlerts, ...orangeAlerts];

    const totalSegments = dataArray.length;
    const greenCount = dataArray.filter(d => d.color === 'Green').length;
    const orangeCount = dataArray.filter(d => d.color === 'Orange').length;
    const redCount = dataArray.filter(d => d.color === 'Red').length;

    const status = {
      total: totalSegments,
      green: totalSegments > 0 ? Math.round((greenCount / totalSegments) * 100) : 0,
      orange: totalSegments > 0 ? Math.round((orangeCount / totalSegments) * 100) : 0,
      red: totalSegments > 0 ? Math.round((redCount / totalSegments) * 100) : 0,
    };
    if (totalSegments > 0) {
      let sum = status.green + status.orange + status.red;
      if (sum !== 100) status.green += (100 - sum);
    }
    return { alerts, networkStatus: status };
  }, [liveData]);


  // --- Socket Connection ---
  useEffect(() => {
    if (!socketRef.current) {
      console.log("Creating socket connection...");
      socketRef.current = io("http://localhost:5000", {
        transports: ["websocket"],
      });
    }

    const socket = socketRef.current;

    socket.on("info", (data) => console.log("Server info:", data));
    
    socket.on("routes_data", (data: { routes: Route[] }) => {
      console.log("Routes from socket:", data.routes);
      setRoutes(data.routes);
    });

    socket.on("traffic_update", (data: any) => {
      console.log("Live update:", data);
      if (!data?.routes) return;
      setLiveData((prev) => {
        const updated = { ...prev };
        data.routes.forEach((r: any) => {
          updated[r.route_id] = {
            ...prev[r.route_id],
            ...r,
            color: r.color as LiveRouteData['color']
          };
        });
        return updated;
      });
    });

    return () => {
      socket.off("info");
      socket.off("routes_data");
      socket.off("traffic_update");
    };
  }, []);

  // --- NEW: Toggle Pause Function ---
  const togglePause = () => {
    const newState = !isPaused;
    setIsPaused(newState);
    if (socketRef.current) {
        // Emit event to backend to stop/start the loop
        socketRef.current.emit("toggle_pause", { paused: newState });
    }
  };


  // --- Render Helpers (Alert Item) ---
  const renderAlertItem = (alert: LiveRouteData, latestLiveData: Record<number, LiveRouteData>, onClick: (id: number) => void) => {
    const latestData = latestLiveData[alert.route_id] || alert;
    const colorStyle = { color: COLOR_MAP[latestData.color] };
    const current = latestData.current_time_min ? latestData.current_time_min.toFixed(1) : 'N/A';
    const usual = latestData.usual_time_min ? latestData.usual_time_min.toFixed(1) : 'N/A';
    const ratio = latestData.congestion_ratio ? ((latestData.congestion_ratio - 1) * 100).toFixed(0) : 'N/A';
    const statusIcon = latestData.color === 'Red' ? '🚨' : '⚠️';
    const is_critical = latestData.is_critical_anomaly;

    return (
      <div
        key={alert.route_id}
        onClick={() => onClick(alert.route_id)} 
        style={{
          padding: '10px', marginBottom: '12px', borderRadius: '6px', 
          border: selectedRouteId === alert.route_id ? `1px solid ${COLOR_MAP[latestData.color]}` : '1px solid #222', 
          backgroundColor: is_critical ? '#220000' : '#111',
          cursor: 'pointer', color: "#fff",
        }}
      >
        <div style={{ fontWeight: 'bold', fontSize: '16px', ...colorStyle }}>
          {statusIcon} {latestData.name} ({latestData.color})
        </div>
        <div style={{ fontSize: '13px' }}>
          Current: <span style={{ fontWeight: 'bold', color: is_critical ? '#fff' : COLOR_MAP.Red }}>{current} min</span> (Usual: {usual} min)
        </div>
        <div style={{ fontSize: '13px', color: '#aaa' }}>
          Travel Time Increase: <span style={{ ...colorStyle, fontWeight: 'bold' }}>{ratio}%</span>
        </div>
      </div>
    );
  };

  const renderNetworkStatus = () => (
    <div style={{ padding: '15px', border: '1px solid #333', borderRadius: '4px', backgroundColor: '#000', color: "#fff" }}>
      <h4 style={{ margin: '0 0 10px 0', fontSize: '16px', color: '#fff' }}>Overall Network Health:</h4>
      <div style={{ display: 'flex', gap: '15px', marginBottom: '10px', fontSize: '14px' }}>
        <span style={{ color: COLOR_MAP.Green }}>🟢 {networkStatus.green}% Green</span>
        <span style={{ color: COLOR_MAP.Orange }}>🟡 {networkStatus.orange}% Orange</span>
        <span style={{ color: COLOR_MAP.Red }}>🔴 {networkStatus.red}% Red</span>
      </div>
      <div style={{ display: 'flex', height: '15px', borderRadius: '4px', overflow: 'hidden', border: '1px solid #444' }}>
        <div style={{ width: `${networkStatus.red}%`, backgroundColor: COLOR_MAP.Red }}></div>
        <div style={{ width: `${networkStatus.orange}%`, backgroundColor: COLOR_MAP.Orange }}></div>
        <div style={{ flexGrow: 1, backgroundColor: COLOR_MAP.Green }}></div>
      </div>
    </div>
  );

  return (
    <div style={{ height: "100%", width: "100%", display: "flex", flexDirection: "column", backgroundColor: '#000' }}>
      
      {/* HEADER */}
      <div style={{
          height: "60px", display: "flex", justifyContent: "space-between", alignItems: "center",
          backgroundColor: '#000', color: "white", padding: "0 20px", borderBottom: '1px solid #222',
          boxShadow: '0 2px 5px rgba(255,255,255,0.05)',
      }}>
        <div style={{ fontWeight: "bold", fontSize: "15px", display: 'flex', alignItems: 'center' }}>
          <img src={logo} alt="Logo" style={{ height: "35px", marginRight: '10px', borderRadius: '4px' }} />
          TRAFFIC PREDICTION REPLAY
        </div>

        <div style={{ display: "flex", gap: "10px" }}>
            {/* --- NEW: PLAY/PAUSE BUTTON --- */}
            <button
                onClick={togglePause}
                style={{
                padding: "8px 16px",
                background: isPaused ? "#4CAF50" : "#FFC107", // Green for Resume, Yellow for Pause 
                color: "black",
                border: "none",
                borderRadius: "4px",
                cursor: "pointer",
                fontWeight: 'bold',
                display: 'flex', alignItems: 'center', gap: '5px'
                }}
            >
                {isPaused ? "▶ RESUME REPLAY" : "⏸ PAUSE REPLAY"}
            </button>
            {/* ----------------------------- */}

            <button
                onClick={() => setShowOnlyCongested((prev) => !prev)}
                style={{
                padding: "8px 12px",
                background: showOnlyCongested ? COLOR_MAP.Red : "#444", 
                color: "white",
                border: `1px solid ${showOnlyCongested ? COLOR_MAP.Red : '#666'}`,
                borderRadius: "4px",
                cursor: "pointer",
                fontWeight: 'bold',
                transition: 'all 0.3s'
                }}
            >
                {showOnlyCongested ? "Show All Routes" : "Filter Congestion"}
            </button>
        </div>
      </div>

      {/* MAIN CONTENT */}
      <div style={{ display: 'flex', flex: 1 ,height:"calc(100vh - 60px)"}}>
        <div style={{ flex: 3, minWidth: '70%', height: 'calc(100vh - 60px)' }}>
          <MapContainer center={[13.0048, 80.2084]} zoom={13} style={{ height: "100%", width: "100%" }}>
            <TileLayer attribution={TILE_ATTRIBUTION} url={DARK_MAP_TILE_URL} />
            <MapCenteringControl selectedRouteId={selectedRouteId} routes={routes} />

            {Object.values(liveData).map((live) => {
                const route = routeGeometries[live.route_id];
                if (!route || !live.color) return null;
                if (showOnlyCongested && live.color !== "Red" && live.color !== "Orange") return null;

                const statusColor = COLOR_MAP[live.color] || "#888";
                const pathOptions = {
                    color: statusColor,
                    weight: selectedRouteId === route.route_id ? 6 : 5,
                    opacity: selectedRouteId === route.route_id ? 1.0 : 0.8,
                };

                return (
                <Polyline key={route.route_id} positions={route.coordinates.map(([lon, lat]) => [lat, lon])} pathOptions={pathOptions}>
                    <Tooltip>
                    <div>
                        <strong>{live.name}</strong><br />
                        Current Time: <span style={{ color: statusColor, fontWeight: "bold" }}>{live.current_time_min ? `${live.current_time_min.toFixed(1)} min` : "N/A"}</span><br />
                        Usual Time: {live.usual_time_min ? `${live.usual_time_min.toFixed(1)} min` : "N/A"}
                    </div>
                    </Tooltip>
                </Polyline>
                );
            })}
          </MapContainer>
        </div>

        {/* SIDEBAR */}
        <div style={{ flex: 1, minWidth: '25%', padding: '15px', backgroundColor: '#000', overflowY:'scroll', borderLeft: '1px solid #222' }}>
          <h3 style={{ marginTop: '0', color: '#fff' }}>Prediction Alerts</h3>
          {renderNetworkStatus()}
          <h4 style={{ borderBottom: '1px solid #222', paddingBottom: '5px', marginTop: '20px', color: '#888' }}>
            Predicted Congestion ({alerts.length})
          </h4>
          {alerts.length > 0 ? (
            alerts.map(alert => renderAlertItem(alert, liveData, setSelectedRouteId))
          ) : (
            <p style={{ color: COLOR_MAP.Green, fontWeight: 'bold' }}>🟢 Model predicts free flow.</p>
          )}
        </div>
      </div>
    </div>
  );
}