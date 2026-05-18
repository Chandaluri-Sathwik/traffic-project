import React, { useEffect, useState, useRef, useMemo } from "react";
import { MapContainer, TileLayer, Polyline, Tooltip, useMap } from "react-leaflet"; 
import io, { Socket } from "socket.io-client";
import "leaflet/dist/leaflet.css";
import logo from "../public/IITM.png";
import * as L from 'leaflet';

// ---- Types ----
interface Route {
  route_id: number;
  name: string;
  coordinates: [number, number][]; // [lon, lat] pairs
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
// HELPER COMPONENT: MAP CENTERING CONTROL (Unchanged)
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
                
                map.flyTo(center, 17, {
                    duration: 1,
                });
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
  
  const DARK_MAP_TILE_URL = "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png";
  const TILE_ATTRIBUTION = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>';

  const COLOR_MAP: Record<LiveRouteData['color'], string> = {
    Green: "#4CAF50",
    Orange: "#FF9800",
    Red: "#FF5252",
  };

  // 💡 NEW: Map route_id to Route object for quick geometry lookup
  const routeGeometries = useMemo(() => {
    return routes.reduce((acc, route) => {
      acc[route.route_id] = route;
      return acc;
    }, {} as Record<number, Route>);
  }, [routes]);


// -------------------------------------------------------------
// COMPUTED DATA
// -------------------------------------------------------------

  // --- Compute Alerts and Network Status ---
  const { alerts, networkStatus } = useMemo(() => {
    const dataArray = Object.values(liveData).filter(d => d.color);
    const redAlerts: LiveRouteData[] = [];
    const orangeAlerts: LiveRouteData[] = [];

    // 1. Filter Alerts - ALWAYS filter to Red/Orange for the sidebar list
    dataArray.forEach(d => {
      if (d.color === "Red") {
        redAlerts.push(d);
      } else if (d.color === "Orange") {
        orangeAlerts.push(d);
      }
    });

    redAlerts.sort((a, b) => (b.congestion_ratio || 0) - (a.congestion_ratio || 0));
    const alerts = [...redAlerts, ...orangeAlerts];

    // 2. Calculate Network Status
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
      if (sum !== 100) {
        status.green += (100 - sum);
      }
    }

    return { alerts, networkStatus: status };
  }, [liveData]);


// -------------------------------------------------------------
// SOCKET CONNECTION (Unchanged)
// -------------------------------------------------------------

  useEffect(() => {
    if (!socketRef.current) {
      console.log("Creating socket connection...");
      socketRef.current = io("http://localhost:5000", {
        transports: ["websocket"],
      });
    }

    const socket = socketRef.current;

    socket.on("info", (data) => {
      console.log("Server info:", data);
    });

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
      console.log("Cleaning up socket listeners...");
      socket.off("info");
      socket.off("routes_data");
      socket.off("traffic_update");
    };
  }, []);

// -------------------------------------------------------------
// RENDER FUNCTIONS (Sidebar)
// -------------------------------------------------------------
  
  // Renders the individual alert item (Uses the latest liveData)
  const renderAlertItem = (
    alert: LiveRouteData, 
    latestLiveData: Record<number, LiveRouteData>,
    onClick: (id: number) => void
  ) => {
    const latestData = latestLiveData[alert.route_id] || alert;
    
    const colorStyle = { color: COLOR_MAP[latestData.color] };
    const current = latestData.current_time_min ? latestData.current_time_min.toFixed(1) : 'N/A';
    const usual = latestData.usual_time_min ? latestData.usual_time_min.toFixed(1) : 'N/A';
    const ratio = latestData.congestion_ratio ? ((latestData.congestion_ratio - 1) * 100).toFixed(0) : 'N/A';
    const statusIcon = latestData.color === 'Red' ? '🚨' : '⚠️';
    const is_critical_anomaly = latestData.is_critical_anomaly;
    
    const backgroundColor = '#111';

    return (
      <div
        key={alert.route_id}
        onClick={() => onClick(alert.route_id)} 
        style={{
          padding: '10px',
          marginBottom: '12px', 
          borderRadius: '6px', 
          border: selectedRouteId === alert.route_id ? `1px solid ${COLOR_MAP[latestData.color]}` : '1px solid #222', 
          backgroundColor: is_critical_anomaly ? '#220000' : backgroundColor,
          cursor: 'pointer',
          color: "#fff",
        }}
        title={`Ratio: x${latestData.congestion_ratio?.toFixed(2)} - Click to locate on map`}
      >
        {is_critical_anomaly && (
            <div style={{
                color: '#fff',
                backgroundColor: COLOR_MAP.Red,
                padding: '4px 8px',
                borderRadius: '3px',
                textAlign: 'center',
                fontWeight: 'bold',
                marginBottom: '4px',
                fontSize: '14px',
                boxShadow: `0 0 5px ${COLOR_MAP.Red}`
            }}>
                🚨CRITICAL INCIDENT DETECTED 🚨
            </div>
        )}

        <div style={{ fontWeight: 'bold', fontSize: '16px', ...colorStyle }}>
          {statusIcon} {latestData.name} ({latestData.color})
        </div>
        <div style={{ fontSize: '13px' }}>
          Current: <span style={{ fontWeight: 'bold', color: is_critical_anomaly ? '#fff' : COLOR_MAP.Red }}>{current} min</span> (Usual: {usual} min)
        </div>
        <div style={{ fontSize: '13px', color: '#aaa' }}>
          Travel Time Increase: <span style={{ ...colorStyle, fontWeight: 'bold' }}>{ratio}%</span>
        </div>
      </div>
    );
  };

  const renderNetworkStatus = () => (
    // ... (unchanged)
    <div style={{ padding: '15px', border: '1px solid #333', borderRadius: '4px', backgroundColor: '#000', color: "#fff" }}>
      <h4 style={{ margin: '0 0 10px 0', fontSize: '16px', color: '#fff' }}>Overall Network Health:</h4>

      <div style={{ display: 'flex', gap: '15px', marginBottom: '10px', fontSize: '14px' }}>
        <span style={{ color: COLOR_MAP.Green }}>🟢 {networkStatus.green}% Green</span>
        <span style={{ color: COLOR_MAP.Orange }}>🟡 {networkStatus.orange}% Orange</span>
        <span style={{ color: COLOR_MAP.Red }}>🔴 {networkStatus.red}% Red</span>
      </div>

      {/* Status Bar Visualization */}
      <div style={{ display: 'flex', height: '15px', borderRadius: '4px', overflow: 'hidden', border: '1px solid #444' }}>
        <div
          title={`${networkStatus.red}% Red`}
          style={{ width: `${networkStatus.red}%`, backgroundColor: COLOR_MAP.Red }}>
        </div>
        <div
          title={`${networkStatus.orange}% Orange`}
          style={{ width: `${networkStatus.orange}%`, backgroundColor: COLOR_MAP.Orange }}>
        </div>
        <div
          title={`${networkStatus.green}% Green`}
          style={{ flexGrow: 1, backgroundColor: COLOR_MAP.Green }}>
        </div>
      </div>
      <p style={{ margin: '10px 0 0 0', fontSize: '12px', color: '#888' }}>Total Segments Monitored: {networkStatus.total}</p>
    </div>
  );


// -------------------------------------------------------------
// MAIN RENDER
// -------------------------------------------------------------

  return (
    <div
      style={{
        height: "100%",
        width: "100%",
        display: "flex",
        flexDirection: "column",
        backgroundColor: '#000',
      }}
    >
      {/* Header (unchanged) */}
      <div
        style={{
          height: "60px",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          backgroundColor: '#000',
          color: "white",
          padding: "0 20px",
          borderBottom: '1px solid #222',
          boxShadow: '0 2px 5px rgba(255,255,255,0.05)',
        }}
      >
        <div style={{ fontWeight: "bold", fontSize: "15px", display: 'flex', alignItems: 'center' }}>
          <img
            src={logo}
            alt="Chennai Police Traffic"
            style={{ height: "35px", marginRight: '10px', borderRadius: '4px' }}
          />
          CHENNAI TRAFFIC DASHBOARD
        </div>

        <div style={{ display: "flex", gap: "10px" }}>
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
            {showOnlyCongested ? "Show All Routes" : "Filter Congestion (Red/Orange)"}
          </button>
        </div>
      </div>

      {/* Main Content Area: Map and Sidebar */}
      <div style={{ display: 'flex', flex: 1 ,height:"calc(100vh - 60px)"}}>
        {/* Interactive Map View */}
        <div style={{ flex: 3, minWidth: '70%', height: 'calc(100vh - 60px)' }}>
          <MapContainer
  center={[13.0048, 80.2084]}
  zoom={13}
  style={{ height: "100%", width: "100%" }}
>
  <TileLayer
    attribution={TILE_ATTRIBUTION}
    url={DARK_MAP_TILE_URL}
  />

  <MapCenteringControl
    selectedRouteId={selectedRouteId}
    routes={routes}
  />

  {/* MODIFIED SECTION: Iterate over liveData and use pathOptions */}
  {Object.values(liveData).map((live) => {
    const route = routeGeometries[live.route_id];

    if (!route || !live.color) return null;

    if (
      showOnlyCongested &&
      live.color !== "Red" &&
      live.color !== "Orange"
    ) {
      return null;
    }

    const statusColor = COLOR_MAP[live.color] || "#888";

    // 💡 CREATE the pathOptions object on every render
    const pathOptions = {
      color: statusColor,
      weight: selectedRouteId === route.route_id ? 6 : 5,
      opacity: selectedRouteId === route.route_id ? 1.0 : 0.8,
    };

    return (
      <Polyline
        key={route.route_id}
        positions={route.coordinates.map(([lon, lat]) => [lat, lon])}
        // 👇 USE the pathOptions prop here
        pathOptions={pathOptions}
      >
        <Tooltip>
          <div>
            <strong>{live.name}</strong>
            <br />
            Current Time:{" "}
            <span style={{ color: statusColor, fontWeight: "bold" }}>
              {live.current_time_min
                ? `${live.current_time_min.toFixed(1)} min`
                : "N/A"}
            </span>
            <br />
            Usual Time:{" "}
            {live.usual_time_min
              ? `${live.usual_time_min.toFixed(1)} min`
              : "N/A"}
            <br />
            Ratio (Current/Usual):{" "}
            {live.congestion_ratio
              ? `x${live.congestion_ratio.toFixed(2)}`
              : "N/A"}
          </div>
        </Tooltip>
      </Polyline>
    );
  })}
</MapContainer>
        </div>

        {/* Live Alert & Summary Panel */}
        <div style={{
          flex: 1,
          minWidth: '25%',
          padding: '15px',
          backgroundColor: '#000',
          overflowY:'scroll',
          borderLeft: '1px solid #222'
        }}>
          <h3 style={{ marginTop: '0', color: '#fff' }}>Live Alerts & Summary</h3>

          {renderNetworkStatus()}

          <h4 style={{ borderBottom: '1px solid #222', paddingBottom: '5px', marginTop: '20px', color: '#888' }}>
            Active Alerts List ({alerts.length} Segments)
          </h4>

          {/* Active Alerts List */}
          {alerts.length > 0 ? (
            alerts.map(alert => renderAlertItem(alert, liveData, setSelectedRouteId))
          ) : (
            <p style={{ color: COLOR_MAP.Green, fontWeight: 'bold' }}>🟢 No major congestion alerts (Red/Orange) right now. Traffic is flowing smoothly.</p>
          )}
        </div>
      </div>
    </div>
  );
}