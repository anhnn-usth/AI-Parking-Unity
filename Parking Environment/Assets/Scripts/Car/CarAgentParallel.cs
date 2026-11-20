
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
//using Debug = UnityEngine.Debug;

using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;

namespace UnityStandardAssets.Vehicles.Car{
    public class CarAgentParallel : Agent
    {
        public float spawnRadius = 2f;
        public float envRadiusX = 3f;
        public float envRadiusZ = 10f;
        public float inTargetMultiplier = 1.5f;
        public GameObject target;
        public Camera[] carCameras;
        public int cameraWidth = 200;
        public int cameraHeight = 200;
        public bool cameraGrayScale = false;
        public SensorCompressionType sensorCompressionType = SensorCompressionType.PNG;
        public bool useLegacyRgbCameraSensors = false;

        [Header("Camera-Based 3D LiDAR Sensor Settings")]
        public bool useLidarSensor = true;
        public CameraBasedLidarSensor lidarSensor;
        public int lidarHorizontalSamplesPerCamera = 16;
        public int lidarVerticalChannels = 4;
        public float lidarHorizontalFov = 90f;
        public float lidarMinVerticalAngle = -10f;
        public float lidarMaxVerticalAngle = 15f;
        public float lidarMinRange = 0.3f;
        public float lidarMaxRange = 20f;
        public float lidarRotationFrequencyHz = 10f;
        public CameraBasedLidarSensor.LidarSamplingMode lidarSamplingMode = CameraBasedLidarSensor.LidarSamplingMode.CameraDepthShader;
        public float lidarRangeNoiseStdDev = 0f;

        [Header("3D Point Cloud Visualization")]
        public bool render3DPointCloud = false;
        public bool show3DPointCloudViewer = true;
        public bool show3DElevationStalks = true;
        public bool drawDebugRays = false;
        [Range(0.02f, 0.3f)]
        public float pointCloudSphereRadius = 0.1f;

        [Header("Hybrid A* Path Generator (Guidance Only)")]
        public bool useHybridAStar = true;
        public HybridAStarPlanner pathPlanner;
        public float waypointReachThreshold = 1.5f;
        public bool visualizeHybridAStarPath = true;
        public bool visualizeHybridAStarCarPoses = true;
        public bool visualizeHybridAStarWheels = true;

        public bool enableLogging = true;

        private CarController carController;
        EnvironmentParameters defaultParameters;
        private Rigidbody rb;
        private int steps = 0;

        private bool nearParkingSpace = false;
        private int parkTriggerCounter = 0;
        private bool inTarget = false;

        private Vector3 startPosition;
        private Quaternion startRotation;

        private Vector3 lastPosition;

        void FixedUpdate(){
            if(useHybridAStar && pathPlanner != null && pathPlanner.HasValidPath){
                pathPlanner.UpdateWaypointProgression(transform.position);
            }

            // Get desicion from python by requesting the next action
            RequestDecision();
            // If agent get's too par from it's target, stop the episode and reset the agent
            if(Mathf.Abs(transform.position.x - target.transform.position.x) > envRadiusX || Mathf.Abs(transform.position.z - target.transform.position.z) > envRadiusZ){
                AddReward(-100f);
                EndEpisode();
            }

        }

        private float CalculateReward(){
            
            // Compare the difference of the previous distance to target to the current one
            // If the agent got closer, reward it. Else penalize it.
            float reward = 0f;

            float totDirectionChangeReward = 0f;
            float totAngleChangeReward = 0f;

            if(lastPosition != Vector3.zero){
                float distanceToTargetX = Mathf.Abs(transform.position.x - target.transform.position.x);
                float distanceToTargetZ = Mathf.Abs(transform.position.z - target.transform.position.z);

                float lastDistanceToTargetX = Mathf.Abs(lastPosition.x - target.transform.position.x);
                float lastDistanceToTargetZ = Mathf.Abs(lastPosition.z - target.transform.position.z);

                float directionChangeX = lastDistanceToTargetX - distanceToTargetX;
                float directionChangeZ = lastDistanceToTargetZ - distanceToTargetZ;

                totDirectionChangeReward = (directionChangeX + directionChangeZ) * 10f;
                totDirectionChangeReward = Mathf.Clamp(totDirectionChangeReward, -1f, 0.75f);
                reward += totDirectionChangeReward;
                //Debug.Log("Direction change rewardX: " + directionChangeX + " rewardZ: " + directionChangeZ + " tot: " + totDirectionChangeReward);
            }

            if(inTarget){
                float angleToTarget = Vector3.Angle(transform.forward, target.transform.forward);
                angleToTarget = Mathf.Clamp(angleToTarget, 0f, 45f);
                float angleReward = (-(1f/45f) * angleToTarget) + 1f;
                //Debug.Log("Angle Reward: " + angleReward);

                totAngleChangeReward = angleReward + 1f;

                // Reward for minimising the angle to the target
                reward += totAngleChangeReward;

                float distanceToTarget = Vector3.Distance(transform.position, target.transform.position);

                // Check if car was able to park and reward it accordingly
                //Debug.Log("Distance to target: " + distanceToTarget + "Angle to target: " + angleToTarget + "Speed: " + carController.CurrentSpeed);
                if(angleToTarget < 5f && distanceToTarget < 1f && carController.CurrentSpeed < 3f){
                    Debug.Log("Car parked!");
                    reward += 100f;
                    EndEpisode();
                }

            }else{
                Vector3 targetToCarVector = transform.position - target.transform.position;
                float targetToCarAngle = Vector3.Angle(targetToCarVector, transform.forward);
                targetToCarAngle = Mathf.Clamp(targetToCarAngle, 0f, 90f);
                float angleToCarReward = (-(1f/180f) * targetToCarAngle) + 1f;
                //Debug.Log("Angle to car Reward: " + angleToCarReward);
                totAngleChangeReward = angleToCarReward;

                reward += totAngleChangeReward;
            }

            //Debug.Log("total direction change reward: " + totDirectionChangeReward + " total angle change reward: " + totAngleChangeReward);
            lastPosition = transform.position;
            return reward;            
        }

        private void SetupHybridAStarPlanner(){
            if(!useHybridAStar){
                return;
            }

            if(pathPlanner == null){
                pathPlanner = GetComponent<HybridAStarPlanner>();
            }
            if(pathPlanner == null){
                pathPlanner = gameObject.AddComponent<HybridAStarPlanner>();
            }

            pathPlanner.waypointReachThreshold = waypointReachThreshold;
            pathPlanner.allowBidirectionalGoalHeading = false;
            pathPlanner.visualizePathInEditor = Application.isEditor && visualizeHybridAStarPath;
            pathPlanner.visualizeCarPoses = visualizeHybridAStarCarPoses;
            pathPlanner.visualizeWheelPositions = visualizeHybridAStarWheels;
            pathPlanner.InitializeVehicleGeometry(carController);
        }

        private void UpdateVectorObservationSize(){
            BehaviorParameters behaviorParams = GetComponent<BehaviorParameters>();
            if(behaviorParams != null && behaviorParams.BrainParameters != null){
                int pathObsSize = useHybridAStar ? (pathPlanner != null ? pathPlanner.ObservationSize : 2) : 0;
                int lidarObsSize = (useLidarSensor && lidarSensor != null) ? lidarSensor.ObservationSize : 0;
                behaviorParams.BrainParameters.VectorObservationSize = 1 + pathObsSize + lidarObsSize;
                behaviorParams.BrainParameters.NumStackedVectorObservations = 1;
            }
        }

        private void SetupLidarSensor(){
            if(!useLidarSensor){
                return;
            }

            if(lidarSensor == null){
                lidarSensor = GetComponent<CameraBasedLidarSensor>();
            }
            if(lidarSensor == null){
                lidarSensor = gameObject.AddComponent<CameraBasedLidarSensor>();
            }

            lidarSensor.horizontalSamplesPerCamera = lidarHorizontalSamplesPerCamera;
            lidarSensor.verticalChannels = Mathf.Max(2, lidarVerticalChannels);
            lidarSensor.horizontalFov = lidarHorizontalFov;
            lidarSensor.minVerticalAngle = lidarMinVerticalAngle;
            lidarSensor.maxVerticalAngle = lidarMaxVerticalAngle;
            lidarSensor.minRange = lidarMinRange;
            lidarSensor.maxRange = lidarMaxRange;
            lidarSensor.rotationFrequencyHz = lidarRotationFrequencyHz;
            lidarSensor.samplingMode = lidarSamplingMode;
            lidarSensor.rangeNoiseStdDev = lidarRangeNoiseStdDev;
            lidarSensor.render3DPointCloud = false;
            lidarSensor.show3DPointCloudViewer = Application.isEditor && show3DPointCloudViewer;
            lidarSensor.show3DElevationStalks = show3DElevationStalks;
            lidarSensor.drawDebugRays = Application.isEditor && drawDebugRays;
            lidarSensor.pointCloudSphereRadius = pointCloudSphereRadius;

            lidarSensor.Initialize(carCameras);

            UpdateVectorObservationSize();

            // FixedUpdate already calls RequestDecision(); disable redundant DecisionRequester if attached
            DecisionRequester decisionRequester = GetComponent<DecisionRequester>();
            if(decisionRequester != null){
                decisionRequester.enabled = false;
            }
        }

        private void AddCameras(){
            // Add car's cameras to the agent
            foreach(Camera c in carCameras){
                // First fetch the camera's gameobject and it's name
                GameObject cameraGameObject = c.gameObject;
                string cameraName = cameraGameObject.name;
            
                // Add cameraSensor to gameObject
                CameraSensorComponent cameraSensorComponent = this.gameObject.AddComponent<CameraSensorComponent>();
                cameraSensorComponent.Camera = c;
                cameraSensorComponent.SensorName = cameraName;
                cameraSensorComponent.Width = cameraWidth;
                cameraSensorComponent.Height = cameraHeight;
                cameraSensorComponent.Grayscale = cameraGrayScale;
                cameraSensorComponent.ObservationStacks = 1;
                cameraSensorComponent.ObservationType = ObservationType.Default;
                cameraSensorComponent.CompressionType = sensorCompressionType;
            }
        }

        private void Reset(){
            // Spawn randomly in defined range
            
            float spawnX = Random.Range(startPosition.x - spawnRadius, startPosition.x + spawnRadius);
            float spawnZ = Random.Range(startPosition.z - spawnRadius, startPosition.z + spawnRadius);
            //Debug.Log("Spawning at: " + spawnX + " " + spawnZ);
            Vector3 spawnPosition = new Vector3(startPosition.x, startPosition.y, spawnZ);

            rb.transform.position = spawnPosition;
            rb.transform.rotation = startRotation;
            rb.linearVelocity = Vector3.zero;
            rb.angularVelocity = Vector3.zero;
            Physics.SyncTransforms();

            if(lidarSensor != null){
                lidarSensor.ResetSensor();
            }

            GenerateGuidingPath();

            steps = 0;
        }

        private void GenerateGuidingPath(){
            if(!useHybridAStar || pathPlanner == null || target == null){
                return;
            }
            pathPlanner.GeneratePath(transform.position, transform.rotation, target.transform.position, target.transform.rotation);
        }

        private void FitCollidersToVisualBody(){
            // Tighten ego vehicle main body BoxCollider so corners and side-mirror bounds do not protrude outside visual mesh
            BoxCollider[] egoBoxColliders = GetComponentsInChildren<BoxCollider>(true);
            foreach(BoxCollider col in egoBoxColliders){
                if(col != null && !col.isTrigger && col.size.z > 0.03f && col.size.z < 0.1f){
                    col.size = new Vector3(0.0164f, col.size.y, 0.0396f);
                    col.center = new Vector3(0f, col.center.y, 0.00125f);
                }
            }

            // Tighten parked obstacle car colliders in the same Environment and disable unused WheelColliders on static parked cars
            Transform envRoot = transform.parent != null ? transform.parent : transform.root;
            if(envRoot != null && envRoot != transform){
                BoxCollider[] envBoxColliders = envRoot.GetComponentsInChildren<BoxCollider>(true);
                foreach(BoxCollider col in envBoxColliders){
                    if(col == null || col.transform.IsChildOf(transform) || col.isTrigger){
                        continue;
                    }
                    bool isObstacleCar = col.CompareTag("Car") ||
                                         (col.transform.parent != null && col.transform.parent.CompareTag("Car"));
                    if(isObstacleCar && col.size.z > 0.03f && col.size.z < 0.1f){
                        col.size = new Vector3(0.0166f, col.size.y, 0.0415f);
                        col.center = new Vector3(0f, col.center.y, 0.00039165735f);
                    }
                }

                WheelCollider[] envWheelColliders = envRoot.GetComponentsInChildren<WheelCollider>(true);
                foreach(WheelCollider wc in envWheelColliders){
                    if(wc != null && !wc.transform.IsChildOf(transform)){
                        wc.enabled = false;
                    }
                }
            }

            Physics.SyncTransforms();
        }

        public override void Initialize(){
            carController = GetComponent<CarController>();
            rb = GetComponent<Rigidbody>();
            defaultParameters = Academy.Instance.EnvironmentParameters;
            
            startPosition = transform.position;
            startRotation = transform.rotation;
            
            // Used for calculating reward
            lastPosition = startPosition;

            // Ensure environment bounds cover all obstacle cars and lateral maneuvering room in Parallel scene
            envRadiusX = Mathf.Max(envRadiusX, 6f);
            envRadiusZ = Mathf.Max(envRadiusZ, 15f);

            FitCollidersToVisualBody();
            SetupHybridAStarPlanner();
            SetupLidarSensor();
            UpdateVectorObservationSize();
            Reset();
            if(useLegacyRgbCameraSensors){
                AddCameras();
            }
        }

        public override void OnEpisodeBegin(){
            Reset();
        }

        public override void CollectObservations(VectorSensor sensor){
            sensor.AddObservation(carController.CurrentSpeed);

            if(useHybridAStar){
                if(pathPlanner != null && pathPlanner.HasValidPath){
                    Vector2 guidingCoord = pathPlanner.GetGuidingCoordinateLocal(transform);
                    sensor.AddObservation(guidingCoord.x);
                    sensor.AddObservation(guidingCoord.y);
                }
                else{
                    sensor.AddObservation(0f);
                    sensor.AddObservation(0f);
                }
            }

            if(useLidarSensor && lidarSensor != null){
                float[] lidarObservations = lidarSensor.Perceive();
                sensor.AddObservation(lidarObservations);
            }
        }

        public override void OnActionReceived(ActionBuffers actions){
            float steering = actions.ContinuousActions[0];
            float accel = actions.ContinuousActions[1];
            float reverse = actions.ContinuousActions[2];

            // Input is from -1 to 1, map values accordingly
            accel = (accel + 1) / 2;
            reverse = (reverse + 1) / 2;

            accel = accel - reverse;

            carController.Move(steering, accel, 0f, 0f);

            steps++;

            float reward = CalculateReward();
            AddReward(reward);

            if(enableLogging){
                Debug.Log("*OnActionReceived * " + "Accel: " + accel + " Steering: " + steering);
            } 
        }

        public override void Heuristic(in ActionBuffers actionsOut)
        {
            ActionSegment<float> continuousActionsOut = actionsOut.ContinuousActions;

            // In multi-environment scenes (Parallel has 24 environments with randomized spawn Z),
            // only apply manual keyboard input to the visible ego vehicle so off-screen environments
            // do not drive blindly into obstacle cars and trigger premature collision logs/resets.
            if (lidarSensor != null && !lidarSensor.IsPrimaryVisualSensor)
            {
                continuousActionsOut[0] = 0f;
                continuousActionsOut[1] = -1f;
                continuousActionsOut[2] = -1f;
                return;
            }

            float steering = Input.GetAxis("Horizontal"); //-1 to 1
            float accel = Input.GetAxis("Accelerate");  //0 to 1
            float reverse = Input.GetAxis("Reverse");   //0 to 1

            // Input from network is between -1 to 1, map values accordingly
            accel = accel * 2 - 1;
            reverse = reverse * 2 - 1;

            continuousActionsOut[0] = steering;
            continuousActionsOut[1] = accel;
            continuousActionsOut[2] = reverse;
            //Debug.Log("*Heuristic* " + "Accel: " + accel + " Steering: " + steering + " Brake: " + brake + "Reverse: " + reverse);
        }

        void OnTriggerEnter(Collider other)
        {
            if(other.gameObject.tag == "Finish"){
                inTarget = true;
                //Debug.Log("In target");
            }
        }

        void OnTriggerExit(Collider other)
        {
            if(other.gameObject.tag == "Finish"){
                inTarget = false;
                //Debug.Log("Out target");
            }
        }

        void OnCollisionEnter(Collision collision)
        {
            print(collision.gameObject.tag);
            if (collision.gameObject.tag == "Wall")
            {
                AddReward(-10f);
                EndEpisode();
            }
        }

        void OnCollisionStay(Collision collision)
        {
            if (collision.gameObject.tag == "Kerb")
            {
                AddReward(-2f);
            }
            else if(collision.gameObject.tag == "Car")
            {
                float reward = -Mathf.Abs(carController.CurrentSpeed) * 50f - 5f;
                //Debug.Log("Collision with car" + reward);
                AddReward(reward);
                EndEpisode();
            }
        }
    }
}





