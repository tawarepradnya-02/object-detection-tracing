
import streamlit as st
from PIL import Image
import pandas as pd
import tempfile
import os

from detector import detect_road_objects
from video_processor import process_video
from road_damage import detect_road_damage


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RoadWatch AI | Road Safety",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# LOAD CSS
# --------------------------------------------------

def load_css():
    try:
        with open("style.css", "r") as f:
            st.markdown(
                f"<style>{f.read()}</style>",
                unsafe_allow_html=True
            )
    except FileNotFoundError:
        st.warning("style.css file not found.")


load_css()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "road_detections": [],
    "road_result": None,
    "video_counts": {},
    "processed_frames": 0,
    "processed_video_path": None,
    "road_damages": [],
    "latest_analysis": "image",
    "image_analyzed": False,
    "damage_result": None,
    "incident_history": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("# 🚦 RoadWatch AI")
    st.caption("Intelligent Road Safety Monitoring")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Image Detection",
            "Video Monitoring",
            "Road Damage Analysis",
            "Analytics",
            "Incident History"
        ]
    )

    st.markdown("---")

    st.markdown("### SYSTEM STATUS")

    st.success("Application Online")
    st.info("YOLO AI Model: Ready")

    st.markdown("---")

    st.caption("RoadWatch AI | Version 1.0")


# --------------------------------------------------
# DASHBOARD HEADER
# --------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <h1>🚦 RoadWatch AI</h1>
        <h3>AI-Powered Road Safety Monitoring System</h3>
        <p>
            Intelligent monitoring of road environments using
            computer vision and artificial intelligence.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)





# --------------------------------------------------
# DYNAMIC DASHBOARD METRICS
# --------------------------------------------------

st.markdown("## Dashboard Overview")

st.caption("Monitor your latest road safety analysis.")

latest_source = st.session_state.get("latest_analysis", "image")

detections = st.session_state.get("road_detections", [])
video_counts = st.session_state.get("video_counts", {})
road_damages = st.session_state.get("road_damages", [])

damage_count = len(road_damages)

vehicle_types = [
    "Car",
    "Motorcycle",
    "Bus",
    "Truck",
    "Bicycle"
]

if latest_source == "damage":

    vehicle_count = 0
    pedestrian_count = 0
    tracked_count = 0

elif latest_source == "video":

    vehicle_count = sum(
        count for name, count in video_counts.items()
        if name in vehicle_types
    )

    pedestrian_count = video_counts.get("Person", 0)
    tracked_count = sum(video_counts.values())

else:

    vehicle_count = sum(
        1 for item in detections
        if item["object"] in vehicle_types
    )

    pedestrian_count = sum(
        1 for item in detections
        if item["object"] == "Person"
    )

    tracked_count = len(detections)


col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("Vehicles Detected", vehicle_count)

with col2:
    st.metric("Pedestrians", pedestrian_count)

with col3:
    st.metric("Tracked Objects", tracked_count)

with col4:
    st.metric("Road Damage Areas", damage_count)

with col5:
    st.metric("Monitoring Status", "Active")
    


# --------------------------------------------------
# DASHBOARD PAGE
# --------------------------------------------------

if page == "Dashboard":

    st.markdown("---")

    st.markdown("## Welcome to RoadWatch AI")

    st.write(
        """
        RoadWatch AI helps monitor road environments through
        AI-based image and video analysis.

        Select a module from the sidebar to begin monitoring.
        """
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            <div class="feature-card">
                <h3>📷 Image Detection</h3>
                <p>
                    Identify cars, motorcycles, buses,
                    trucks and pedestrians.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            """
            <div class="feature-card">
                <h3>🎥 Video Monitoring</h3>
                <p>
                    Analyze traffic videos and track
                    detected road objects.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )


# --------------------------------------------------
# IMAGE DETECTION
# --------------------------------------------------

elif page == "Image Detection":

    st.markdown("---")

    st.markdown("## 📷 AI Road Image Detection")

    st.caption(
        "Upload a road image to identify vehicles and pedestrians."
    )

    uploaded_file = st.file_uploader(
        "Upload Road Image",
        type=["jpg", "jpeg", "png"],
        key="road_image"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.markdown("### Original Road Image")

        st.image(
            image,
            use_container_width=True
        )

        if st.button(
            "🚀 Analyze Road Image",
            use_container_width=True
        ):

            with st.spinner("AI is analyzing the road image..."):

                detected_image, detected_objects = detect_road_objects(
                    image
                )

                st.session_state.road_result = detected_image
                st.session_state.road_detections = detected_objects
                st.session_state.latest_analysis = "image"
                st.session_state.image_analyzed = True

            st.rerun()

        if st.session_state.image_analyzed and st.session_state.road_result is not None:

            st.markdown("---")

            st.markdown("### 🎯 AI Detection Results")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.image(
                    st.session_state.road_result,
                    caption="Detected Road Objects",
                    use_container_width=True
                )

            with result_col2:

                detected_objects = st.session_state.road_detections

                if detected_objects:

                    st.success(
                        f"{len(detected_objects)} objects detected"
                    )

                    detection_df = pd.DataFrame(detected_objects)

                    st.dataframe(
                        detection_df,
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.warning(
                        "No supported road objects detected."
                    )

    else:

        st.info("Upload a road image to start AI detection.")


# --------------------------------------------------
# VIDEO MONITORING
# --------------------------------------------------

elif page == "Video Monitoring":

    st.markdown("---")

    st.markdown("## 🎥 AI Video Monitoring")

    st.caption(
        "Upload a traffic video to analyze and track road objects."
    )

    uploaded_video = st.file_uploader(
        "Upload Traffic Video",
        type=["mp4", "avi", "mov"],
        key="road_video"
    )

    if uploaded_video is not None:

        st.markdown("### Original Traffic Video")

        st.video(uploaded_video)

        if st.button(
            "🚀 Analyze Traffic Video",
            use_container_width=True
        ):

            video_path = None
            output_path = None

            try:

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_video:

                    temp_video.write(uploaded_video.getvalue())
                    video_path = temp_video.name

                with st.spinner(
                    "AI is analyzing your traffic video..."
                ):

                    (
                        video_counts,
                        processed_frames,
                        output_path
                    ) = process_video(video_path)

                st.session_state.video_counts = video_counts
                st.session_state.processed_frames = processed_frames
                st.session_state.processed_video_path = output_path
                st.session_state.latest_analysis = "video"

                st.success("Video analysis completed!")

            except Exception as e:

                st.error(f"Video processing failed: {e}")

            finally:

                if video_path and os.path.exists(video_path):
                    os.remove(video_path)

    # VIDEO RESULTS

    if st.session_state.processed_frames > 0:

        st.markdown("---")

        st.markdown("### 📊 Video Analysis Results")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Frames Processed",
                st.session_state.processed_frames
            )

        with col2:

            st.metric(
                "Unique Tracked Categories",
                len(st.session_state.video_counts)
            )

        video_counts = st.session_state.video_counts

        if video_counts:

            st.markdown("### 🚘 Object Tracking Summary")

            video_df = pd.DataFrame(
                list(video_counts.items()),
                columns=["Object Category", "Unique Track IDs"]
            )

            st.dataframe(
                video_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "No supported road objects were tracked."
            )

        # PROCESSED VIDEO

        st.markdown("---")

        st.markdown("### 🎬 Processed Video")

        output_path = st.session_state.processed_video_path

        if output_path and os.path.exists(output_path):

            file_size = os.path.getsize(output_path)

            st.write(
                f"Processed video size: {file_size / 1024:.2f} KB"
            )

            if file_size > 0:

                try:

                    with open(output_path, "rb") as video_file:

                        video_bytes = video_file.read()

                    st.video(video_bytes)

                except Exception as e:

                    st.error(
                        f"Unable to play processed video: {e}"
                    )

            else:

                st.error("The processed video is empty.")

        else:

            st.error("Processed video file was not created.")

    else:

        if uploaded_video is None:

            st.info("Upload a traffic video to begin monitoring.")




# --------------------------------------------------
# ROAD DAMAGE ANALYSIS
# --------------------------------------------------

elif page == "Road Damage Analysis":

    st.markdown("---")
    st.markdown("## 🛣️ Road Damage Analysis")

    st.caption(
        "Upload a road image for pothole and road damage analysis."
    )

    damage_file = st.file_uploader(
        "Upload Road Damage Image",
        type=["jpg", "jpeg", "png"],
        key="damage_image"
    )

    if damage_file is not None:

        damage_image = Image.open(damage_file).convert("RGB")

        st.image(
            damage_image,
            caption="Uploaded Road Image",
            use_container_width=True
        )

        if st.button(
            "🔍 Analyze Road Damage",
            use_container_width=True
        ):

            with st.spinner("Checking road damage model..."):

                result_image, damages, error = detect_road_damage(
                    damage_image
                )

            if error:
                        st.warning(error)
                        st.session_state.road_damages = []
                        st.session_state.road_damage_result = None

            else:
                        st.session_state.road_damages = damages

                        if damages:
                            incident_record = {
                                "Incident Type": "Road Damage",
                                "Damage Areas": len(damages),
                                "Damage Categories": ", ".join(
                                    sorted(set(
                                        item["damage"] for item in damages
                                    ))
                                ),
                                "Status": "Detected"
                            }

                            st.session_state.incident_history.append(
                                incident_record
                            )

                        st.session_state.road_damage_result = result_image
                        st.session_state.latest_analysis = "damage"               

        # DISPLAY RESULTS

        if st.session_state.get("road_damage_result") is not None:

            st.markdown("---")
            st.markdown("### 🎯 Road Damage Detection Results")

            st.image(
                st.session_state.road_damage_result,
                caption="Detected Road Damage",
                use_container_width=True
            )

            damages = st.session_state.road_damages

            if damages:

                damage_df = pd.DataFrame(damages)

                st.success(
                    f"Detected {len(damages)} road damage area(s)."
                )

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Total Damage Areas",
                        len(damages)
                    )

                with col2:
                    st.metric(
                        "Damage Types",
                        damage_df["damage"].nunique()
                    )

                st.markdown("### Detection Details")

                st.dataframe(
                    damage_df,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info("No road damage detected.")

    else:

        st.info("Upload a road image to start road damage analysis.")

# --------------------------------------------------
# ANALYTICS
# --------------------------------------------------



elif page == "Analytics":

    st.markdown("---")
    st.markdown("## 📊 Road Monitoring Analytics")

    st.caption(
        "Visual insights into traffic monitoring and road damage detection."
    )

    # Retrieve stored data
    video_counts = st.session_state.get("video_counts", {})
    road_damages = st.session_state.get("road_damages", [])

    vehicle_types = ["Car", "Motorcycle", "Bus", "Truck", "Bicycle"]

    vehicle_count = sum(
        video_counts.get(name, 0) for name in vehicle_types
    )

    pedestrian_count = video_counts.get("Person", 0)
    tracked_count = sum(video_counts.values())
    damage_count = len(road_damages)

    # Summary cards
    st.markdown("### 📈 Monitoring Summary")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("🚗 Vehicles", vehicle_count)

    with col2:
        st.metric("🚶 Pedestrians", pedestrian_count)

    with col3:
        st.metric("📡 Tracked Objects", tracked_count)

    with col4:
        st.metric("🛣️ Road Damage Areas", damage_count)

    st.markdown("---")

    # Traffic Analytics
    st.markdown("### 🚗 Traffic Detection Analytics")

    if video_counts:

        analytics_df = pd.DataFrame(
            list(video_counts.items()),
            columns=["Object", "Count"]
        )

        chart_col, table_col = st.columns(2)

        with chart_col:
            st.markdown("#### Object-wise Detection")
            st.bar_chart(
                analytics_df.set_index("Object")
            )

        with table_col:
            st.markdown("#### Detection Statistics")
            st.dataframe(
                analytics_df,
                use_container_width=True,
                hide_index=True
            )

    else:
        st.info("Analyze a traffic video to generate traffic analytics.")

    st.markdown("---")

    # Road Damage Analytics
    st.markdown("### 🛣️ Road Damage Analytics")

    if road_damages:

        damage_df = pd.DataFrame(road_damages)

        if "damage" in damage_df.columns:

            damage_counts = (
                damage_df["damage"]
                .value_counts()
                .reset_index()
            )

            damage_counts.columns = ["Damage Type", "Count"]

            damage_col1, damage_col2 = st.columns(2)

            with damage_col1:
                st.markdown("#### Damage Category Breakdown")
                st.bar_chart(
                    damage_counts.set_index("Damage Type")
                )

            with damage_col2:
                st.markdown("#### Damage Statistics")
                st.dataframe(
                    damage_counts,
                    use_container_width=True,
                    hide_index=True
                )

        else:
            st.info("Damage category information is unavailable.")

    else:
        st.info("Analyze a road image to generate road damage analytics.")

    st.markdown("---")

    # Analytics Report
    st.markdown("### 📋 Analytics Report")

    report_col1, report_col2 = st.columns(2)

    with report_col1:
        st.metric("Total Detection Categories", len(video_counts))

    with report_col2:
        st.metric("Total Recorded Damage Areas", damage_count)

    st.caption(
        "RoadWatch AI | Analytics generated from stored monitoring results."
    )




# --------------------------------------------------
# INCIDENT HISTORY
# --------------------------------------------------

elif page == "Incident History":

    st.markdown("---")
    st.markdown("## 📋 Incident History")

    st.caption(
        "View recorded road damage and monitoring incidents."
    )

    incidents = st.session_state.get("incident_history", [])

    if incidents:

        incident_df = pd.DataFrame(incidents)

        st.markdown("### Recorded Incidents")

        st.metric("Total Incidents", len(incidents))

        st.dataframe(
            incident_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No incidents recorded yet. Analyze road images "
            "or traffic videos to generate incident records."
        )

    


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div class="footer">
        <p>🚦 RoadWatch AI | Intelligent Road Safety Monitoring</p>
        <p>Powered by Python, YOLO and Computer Vision</p>
    </div>
    """,
    unsafe_allow_html=True
)
