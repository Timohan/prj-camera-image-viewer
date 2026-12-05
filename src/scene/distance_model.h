#ifndef DISTANCE_MODEL_H
#define DISTANCE_MODEL_H

#include <memory>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include "camera_image.h"
#include "network/vision_transformer.h"

/*!
 * \brief DistanceModel
 * vision transformer of prj-camera-image-learner that predicts the distance of every pixel of an image and which pixels
 * are sky, the model must have the sky output. A model with the surface output also predicts which neighbouring pixels
 * are on the same surface (the edges between the surfaces). A model with the object output also predicts the object of
 * every pixel (its class and the box of a car or a person). A model with the object coordinates gives the center of
 * the box of a pixel from its point and its coordinates in the box (objectCenterByCoordinates() of pixel_label.h), it is
 * nearer than the center output (the step 9 test: cars 0.53 m against 0.59 m, people 0.44 m against 0.68 m).
 */
class DistanceModel
{
public:
    DistanceModel();

    bool load(const std::string &filename);
    const std::vector<VisionTransformer::Camera> &getCameras() const;
    // distances (mm) and sky (1) or not (0) of every pixel of an image, connections of every pixel to its right and lower
    // neighbour (CameraImage::ConnectedRight, ConnectedDown), empty if the model has no surface output, object of every
    // pixel, empty if the model has no object output
    struct Prediction {
        std::vector<double> distances;
        std::vector<uint8_t> sky;
        std::vector<uint8_t> connections;
        std::vector<CameraImage::ObjectPixel> objects;
    };
    bool hasObjectOutput() const;
    bool hasObjectIds() const;

    std::vector<Prediction> predict(const std::vector<const cv::Mat *> &images) const;

private:
    std::unique_ptr<VisionTransformer> m_network;
    float m_targetMean;     // distance in meters = exp(output*m_targetScale + m_targetMean)
    float m_targetScale;
    // the unit ray of every pixel of the network input for the object coordinates (VisionTransformer::objectCoordinateRays()),
    // empty if the model has no object coordinates or the rays are not known: then the boxes come from the center outputs
    std::vector<float> m_coordRays;
};

#endif // DISTANCE_MODEL_H
