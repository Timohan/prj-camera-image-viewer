#include "distance_model.h"
#include <algorithm>
#include <chrono>
#include <functional>
#include <memory>
#include <cmath>
#include <thread>
#include "global_log.h"
#include "network/pixel_label.h"
#include "camera_image.h"
#include "stereo/stereo_matcher.h"

#define MM_PER_METER        1000.0
// colors 0..1 are moved to -0.5..0.5 like in the training of prj-camera-image-learner (ImageSamples)
#define COLOR_OFFSET        0.5f
#define SHAPE_MIN_PIXELS    20      // smaller objects keep their predicted distances
// the difference of the predicted distances and the shape is smoothed within this many pixels (the median), 0: one
// median of the whole object; the best of 0, 1, 2, 4 and 8 in 16 step 9 test scenes: the coordinates of the cars are
// less exact (0.34 m against 0.10 m of the people), so their distances give the form beyond 2 pixels
#define SHAPE_CAR_RADIUS    2
#define SHAPE_PERSON_RADIUS 0

DistanceModel::DistanceModel() :
    m_targetMean(0.0f),
    m_targetScale(1.0f)
{
}

/*!
 * \brief DistanceModel::load
 * \param filename model file of prj-camera-image-learner
 * \return true on success
 */
bool DistanceModel::load(const std::string &filename)
{
    m_network = VisionTransformer::load(filename, &m_targetMean, &m_targetScale);
    if (!m_network) {
        return false;
    }
    const VisionTransformer::Config &config = m_network->getConfig();
    if (!config.skyOutput) {
        TG_ERROR_LOG(filename, "has no sky output, train a new model with prj-camera-image-learner");
        m_network.reset();
        return false;
    }
    m_coordRays.clear();
    // the joint model has no coordinates in forwardGroup(), it keeps the center outputs
    if (config.objectOutput && config.objectCoordinates && config.cameraGroup <= 1
        && !m_network->objectCoordinateRays(&m_coordRays)) {
        m_coordRays.clear();
        TG_ERROR_LOG(filename, "has the object coordinates but not the rays of its cameras, the box centers come from the center outputs");
    }
    TG_DEBUG_LOG("Model", filename + ":", std::to_string(config.width) + "x" + std::to_string(config.height), "pixels,",
                 std::to_string(config.patchSize) + "x" + std::to_string(config.patchSize), "tokens,",
                 m_network->getParameterCount(), "weights,",
                 config.surfaceOutput ? "edges of the surfaces from the model" : "edges from the distance jumps",
                 config.geoInputs > 0 ? ", distances also from the other cameras (matching)" : "",
                 config.objectOutput ? ", objects of the pixels (cars and people)" : "",
                 m_coordRays.empty() ? "" : ", box centers by the object coordinates",
                 config.cameraGroup > 1 ? ", joint model of " + std::to_string(config.cameraGroup) + " cameras" : std::string());
    return true;
}

/*!
 * \brief DistanceModel::hasObjectOutput
 * \return true if the model predicts the objects of the pixels
 */
bool DistanceModel::hasObjectOutput() const
{
    return m_network && m_network->getConfig().objectOutput;
}

/*!
 * \brief DistanceModel::hasObjectIds
 * \return true if the model predicts also the world boxes and the ids of the objects
 */
bool DistanceModel::hasObjectIds() const
{
    return m_network && m_network->getConfig().objectIds;
}

/*!
 * \brief DistanceModel::getCameras
 * \return cameras and lenses of the training images, empty if the model file has not them
 */
const std::vector<VisionTransformer::Camera> &DistanceModel::getCameras() const
{
    return m_network->getCameras();
}

/*!
 * \brief DistanceModel::predict
 * predicts the distances of the images, every image in its own thread. A model with the geo inputs gets also the
 * distances from the other cameras: the images are matched first like in the training (StereoMatcher, .geo files of
 * the learner), with the cameras of the model. The joint model (cameraGroup > 1) predicts the images of all cameras at
 * once (VisionTransformer::forwardGroup()), the images must be the cameras 1, 2, ... of the model.
 * \param images RGB images of the cameras 1, 2, ... of the model, they must fit into the image size of the model
 * \return distance (mm), sky and connections of every pixel of every image, empty lists for an image that does not fit
 */
std::vector<DistanceModel::Prediction> DistanceModel::predict(const std::vector<const cv::Mat *> &images) const
{
    std::vector<Prediction> result(images.size());
    const VisionTransformer::Config &config = m_network->getConfig();
    std::vector<StereoMatcher::GeoMap> geo;
    if (config.geoInputs > 0) {
        // image i is from camera i + 1 of the model
        std::vector<VisionTransformer::Camera> cameras;
        std::vector<const uint8_t *> colors;
        for (size_t i=0;i<images.size();i++) {
            const VisionTransformer::Camera *found = nullptr;
            for (const VisionTransformer::Camera &camera : m_network->getCameras()) {
                if (camera.number == i + 1) {
                    found = &camera;
                }
            }
            const cv::Mat &image = *images[i];
            if (!found || image.type() != CV_8UC3 || !image.isContinuous() || image.cols != static_cast<int>(found->width)
                || image.rows != static_cast<int>(found->height)) {
                TG_ERROR_LOG("Image", i + 1, "is not of camera", i + 1, "of the model, the cameras cannot be matched");
                return result;
            }
            cameras.push_back(*found);
            colors.push_back(image.data);
        }
        StereoMatcher matcher;
        if (!matcher.setCameras(cameras)) {
            return result;
        }
        const auto start = std::chrono::steady_clock::now();
        geo = matcher.match(colors);
        if (geo.size() != images.size()) {
            return result;
        }
        TG_DEBUG_LOG("Cameras matched in", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), "s");
    }
    for (const cv::Mat *image : images) {
        if (image->cols > config.width || image->rows > config.height) {
            TG_ERROR_LOG("Image is", std::to_string(image->cols) + "x" + std::to_string(image->rows),
                         "but the model is for", std::to_string(config.width) + "x" + std::to_string(config.height));
            return result;
        }
    }
    // the joint model predicts the images of all cameras of the scene together
    const bool joint = config.cameraGroup > 1;
    if (joint && images.size() != static_cast<size_t>(config.cameraGroup)) {
        TG_ERROR_LOG("The model sees", config.cameraGroup, "cameras at once, but the scene has", images.size(), "images");
        return result;
    }
    // network inputs and outputs of every image
    const size_t pixels = static_cast<size_t>(config.width)*config.height;
    const int channels = config.inputChannels();
    struct Buffers {
        std::vector<float> input, output, skyOutput, surfaceOutput, objectOutput, objectCoordOutput;
    };
    std::vector<Buffers> buffers(images.size());
    auto prepareImage = [&](size_t index) {
        const cv::Mat &image = *images[index];
        // image is padded with 0 on the right and bottom to the size of the model
        Buffers &buffer = buffers[index];
        buffer.input.assign(pixels*channels, 0.0f);
        buffer.output.assign(pixels, 0.0f);
        buffer.skyOutput.assign(pixels, 0.0f);
        buffer.surfaceOutput.assign(config.surfaceOutput ? pixels*SURFACE_OUTPUT_COUNT : 0, 0.0f);
        buffer.objectOutput.assign(pixels*static_cast<size_t>(config.objectValues()), 0.0f);
        buffer.objectCoordOutput.assign(m_coordRays.empty() ? 0 : pixels*OBJECT_COORD_COUNT, 0.0f);
        std::vector<float> &input = buffer.input;
        for (int y=0;y<image.rows;y++) {
            const cv::Vec3b *row = image.ptr<cv::Vec3b>(y);
            for (int x=0;x<image.cols;x++) {
                float *pixel = input.data() + (static_cast<size_t>(y)*config.width + x)*channels;
                // the images are RGB (CameraImage::load converts the BGR of OpenCV), like the training of the learner
                // (ImageSamples::getInput), so the colors are given in their own order
                for (int c=0;c<3;c++) {
                    pixel[c] = static_cast<float>(row[x][c])/255.0f - COLOR_OFFSET;
                }
                if (!geo.empty()) {
                    const size_t i = static_cast<size_t>(y)*image.cols + x;
                    VisionTransformer::geoInput(geo[index].distance[i], geo[index].score[i], geo[index].unique[i],
                                                m_targetMean, m_targetScale, pixel + 3);
                }
            }
        }
    };
    auto convertImage = [&](size_t index) {
        const cv::Mat &image = *images[index];
        const std::vector<float> &output = buffers[index].output;
        const std::vector<float> &skyOutput = buffers[index].skyOutput;
        const std::vector<float> &surfaceOutput = buffers[index].surfaceOutput;
        const std::vector<float> &objectOutput = buffers[index].objectOutput;
        const std::vector<float> &objectCoordOutput = buffers[index].objectCoordOutput;
        Prediction &prediction = result[index];
        prediction.distances.resize(static_cast<size_t>(image.cols)*image.rows);
        prediction.sky.resize(prediction.distances.size());
        prediction.connections.resize(config.surfaceOutput ? prediction.distances.size() : 0);
        prediction.objects.resize(config.objectOutput ? prediction.distances.size() : 0);
        for (int y=0;y<image.rows;y++) {
            for (int x=0;x<image.cols;x++) {
                const size_t source = static_cast<size_t>(y)*config.width + x;
                const size_t pixel = static_cast<size_t>(y)*image.cols + x;
                prediction.distances[pixel] = std::exp(static_cast<double>(output[source]*m_targetScale + m_targetMean))*MM_PER_METER;
                // sky logit above 0 is probability above 0.5
                prediction.sky[pixel] = skyOutput[source] > 0.0f ? 1 : 0;
                if (config.surfaceOutput) {
                    // connection logit above 0 is the same surface
                    const float *surface = surfaceOutput.data() + source*SURFACE_OUTPUT_COUNT;
                    prediction.connections[pixel] = static_cast<uint8_t>((surface[SURFACE_RIGHT] > 0.0f ? CameraImage::ConnectedRight : 0)
                                                                         | (surface[SURFACE_DOWN] > 0.0f ? CameraImage::ConnectedDown : 0));
                }
                if (config.objectOutput && !prediction.sky[pixel]) {
                    // class of the largest logit and its softmax probability, the box values like ImageSamples::getObjectTable()
                    const float *values = objectOutput.data() + source*static_cast<size_t>(config.objectValues());
                    const int best = static_cast<int>(std::max_element(values, values + OBJECT_CLASS_COUNT) - values);
                    double sum = 0.0;
                    for (int c=0;c<OBJECT_CLASS_COUNT;c++) {
                        sum += std::exp(static_cast<double>(values[c] - values[best]));
                    }
                    CameraImage::ObjectPixel &object = prediction.objects[pixel];
                    object.objectClass = static_cast<uint8_t>(best);
                    object.probability = static_cast<uint8_t>(std::lround(100.0/sum));
                    for (int k=0;k<3;k++) {
                        object.center[k] = values[OBJECT_CENTER + k]*OBJECT_CENTER_SCALE;
                        object.size[k] = std::exp(values[OBJECT_SIZE + k]);
                    }
                    if (!objectCoordOutput.empty()) {
                        // the point of the pixel minus its coordinates in its predicted box
                        objectCenterByCoordinates(m_coordRays.data() + source*3,
                                                  static_cast<float>(prediction.distances[pixel]/MM_PER_METER),
                                                  objectCoordOutput.data() + source*OBJECT_COORD_COUNT, values,
                                                  object.center);
                    }
                    const float length = std::hypot(values[OBJECT_HEADING], values[OBJECT_HEADING + 1]);
                    object.heading[0] = length > 0.0f ? values[OBJECT_HEADING]/length : 1.0f;
                    object.heading[1] = length > 0.0f ? values[OBJECT_HEADING + 1]/length : 0.0f;
                    if (config.objectIds) {
                        object.hasId = true;
                        for (int k=0;k<3;k++) {
                            object.worldCenter[k] = values[OBJECT_WORLD_CENTER + k]*OBJECT_CENTER_SCALE;
                        }
                        const float worldLength = std::hypot(values[OBJECT_WORLD_HEADING], values[OBJECT_WORLD_HEADING + 1]);
                        object.worldHeading[0] = worldLength > 0.0f ? values[OBJECT_WORLD_HEADING]/worldLength : 1.0f;
                        object.worldHeading[1] = worldLength > 0.0f ? values[OBJECT_WORLD_HEADING + 1]/worldLength : 0.0f;
                        std::copy_n(values + OBJECT_ID, OBJECT_ID_SIZE, object.id);
                    }
                }
            }
        }
        if (!objectCoordOutput.empty()) {
            shapeObjects(image.cols, image.rows, objectCoordOutput.data(), &prediction);
        }
    };
    auto runThreads = [&](const std::function<void(size_t)> &function) {
        std::vector<std::thread> threads;
        for (size_t i=0;i<images.size();i++) {
            threads.emplace_back(function, i);
        }
        for (std::thread &thread : threads) {
            thread.join();
        }
    };
    if (joint) {
        // the joint blocks of the model compare the tokens of all images, forwardGroup() uses all CPU threads
        runThreads(prepareImage);
        std::vector<std::unique_ptr<VisionTransformer::Workspace>> workspaceList;
        std::vector<VisionTransformer::Workspace *> workspaces;
        std::vector<const float *> inputs;
        VisionTransformer::GroupOutputs outputs;
        for (Buffers &buffer : buffers) {
            workspaceList.push_back(std::make_unique<VisionTransformer::Workspace>(*m_network));
            workspaces.push_back(workspaceList.back().get());
            inputs.push_back(buffer.input.data());
            outputs.output.push_back(buffer.output.data());
            outputs.skyOutput.push_back(buffer.skyOutput.data());
            outputs.surfaceOutput.push_back(config.surfaceOutput ? buffer.surfaceOutput.data() : nullptr);
            outputs.objectOutput.push_back(config.objectOutput ? buffer.objectOutput.data() : nullptr);
        }
        m_network->forwardGroup(workspaces, inputs, outputs,
                                static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
        runThreads(convertImage);
        return result;
    }
    // every image alone, every image in its own thread
    runThreads([&](size_t index) {
        prepareImage(index);
        Buffers &buffer = buffers[index];
        VisionTransformer::Workspace workspace(*m_network);
        m_network->forward(&workspace, buffer.input.data(), buffer.output.data(), buffer.skyOutput.data(),
                           config.surfaceOutput ? buffer.surfaceOutput.data() : nullptr,
                           config.objectOutput ? buffer.objectOutput.data() : nullptr, nullptr,
                           buffer.objectCoordOutput.empty() ? nullptr : buffer.objectCoordOutput.data());
        convertImage(index);
        // the buffers of the image are not needed anymore
        buffer = Buffers();
    });
    return result;
}

/*!
 * \brief DistanceModel::shapeObjects
 * see distance_model.h
 * \param width, height size of the image (the network input is padded to the right and the bottom)
 */
void DistanceModel::shapeObjects(int width, int height, const float *coords, Prediction *prediction) const
{
    const VisionTransformer::Config &config = m_network->getConfig();
    const size_t pixels = static_cast<size_t>(width)*static_cast<size_t>(height);
    const std::vector<CameraImage::ObjectPixel> &objects = prediction->objects;
    const std::vector<uint8_t> &connections = prediction->connections;
    prediction->shapedDistances = prediction->distances;
    auto isBox = [&](size_t i) {
        return objects[i].objectClass >= OBJECT_FIRST_BOX_CLASS && objects[i].objectClass < OBJECT_CLASS_COUNT;
    };
    // the neighbours of the same object: the same class and on the same surface (the predicted edges)
    auto joined = [&](size_t a, size_t b, bool right) {
        if (!isBox(b) || objects[a].objectClass != objects[b].objectClass) {
            return false;
        }
        return connections.empty() || (connections[a] & (right ? CameraImage::ConnectedRight : CameraImage::ConnectedDown));
    };
    std::vector<double> shaped(pixels, 0.0);
    std::vector<int> group(pixels, -1);
    std::vector<size_t> stack, members;
    int groups = 0;
    for (size_t start=0;start<pixels;start++) {
        if (group[start] >= 0 || !isBox(start)) {
            continue;
        }
        members.clear();
        stack.assign(1, start);
        group[start] = groups;
        while (!stack.empty()) {
            const size_t i = stack.back();
            stack.pop_back();
            members.push_back(i);
            const size_t x = i%static_cast<size_t>(width), y = i/static_cast<size_t>(width);
            auto visit = [&](size_t j) {
                if (group[j] < 0) {
                    group[j] = groups;
                    stack.push_back(j);
                }
            };
            if (x + 1 < static_cast<size_t>(width) && joined(i, i + 1, true)) visit(i + 1);
            if (x > 0 && joined(i - 1, i, true) && objects[i - 1].objectClass == objects[i].objectClass) visit(i - 1);
            if (y + 1 < static_cast<size_t>(height) && joined(i, i + static_cast<size_t>(width), false)) visit(i + static_cast<size_t>(width));
            if (y > 0 && joined(i - static_cast<size_t>(width), i, false)) visit(i - static_cast<size_t>(width));
        }
        groups++;
        if (members.size() < SHAPE_MIN_PIXELS) {
            continue;
        }
        // one box of the object: the medians of the centers and the log sizes, the mean heading
        float center[3], size[3];
        std::vector<float> values(members.size());
        for (int k=0;k<3;k++) {
            for (size_t m=0;m<members.size();m++) {
                values[m] = objects[members[m]].center[k];
            }
            std::nth_element(values.begin(), values.begin() + static_cast<long>(values.size()/2), values.end());
            center[k] = values[values.size()/2];
            for (size_t m=0;m<members.size();m++) {
                values[m] = std::log(std::max(1e-3f, objects[members[m]].size[k]));
            }
            std::nth_element(values.begin(), values.begin() + static_cast<long>(values.size()/2), values.end());
            size[k] = std::exp(values[values.size()/2]);
        }
        double c = 0.0, s = 0.0;
        for (size_t i : members) {
            c += objects[i].heading[0];
            s += objects[i].heading[1];
        }
        const double length = std::hypot(c, s);
        c = length > 0.0 ? c/length : 1.0;
        s = length > 0.0 ? s/length : 0.0;
        // front and right of the object like objectCenterByCoordinates(), the y of the coordinates is up
        const double front[3] = { s, 0.0, c }, right[3] = { c, 0.0, -s };
        for (size_t i : members) {
            const size_t source = (i/static_cast<size_t>(width))*static_cast<size_t>(config.width) + i%static_cast<size_t>(width);
            const float *coord = coords + source*OBJECT_COORD_COUNT;
            const float *ray = m_coordRays.data() + source*3;
            const double local[3] = { coord[0]*size[0], coord[1]*size[1], coord[2]*size[2] };
            double along = 0.0;
            for (int k=0;k<3;k++) {
                const double point = center[k] + local[0]*right[k] + local[2]*front[k] - (k == 1 ? local[1] : 0.0);
                along += point*ray[k];
            }
            shaped[i] = along*MM_PER_METER;
        }
        // the shape is placed by the predicted distances: the difference of the predicted distance and the shape of
        // every pixel is smoothed (the median of the pixels of the object within shapeRadius), so the shape keeps
        // the fine form and the distances the larger form (0: one median of the whole object)
        const int radius = objects[members[0]].objectClass >= CameraImage::FIRST_PERSON_CLASS ? SHAPE_PERSON_RADIUS
                                                                                                : SHAPE_CAR_RADIUS;
        std::vector<double> offsets;
        offsets.reserve(members.size());
        if (radius <= 0) {
            for (size_t i : members) {
                offsets.push_back(prediction->distances[i] - shaped[i]);
            }
            std::nth_element(offsets.begin(), offsets.begin() + static_cast<long>(offsets.size()/2), offsets.end());
            const double offset = offsets[offsets.size()/2];
            for (size_t i : members) {
                if (shaped[i] + offset > 0.0) {
                    prediction->shapedDistances[i] = shaped[i] + offset;
                }
            }
            continue;
        }
        const int g = groups - 1;
        for (size_t i : members) {
            const int x0 = static_cast<int>(i%static_cast<size_t>(width)), y0 = static_cast<int>(i/static_cast<size_t>(width));
            offsets.clear();
            for (int y=std::max(0, y0 - radius);y<=std::min(height - 1, y0 + radius);y++) {
                for (int x=std::max(0, x0 - radius);x<=std::min(width - 1, x0 + radius);x++) {
                    const size_t j = static_cast<size_t>(y)*static_cast<size_t>(width) + static_cast<size_t>(x);
                    if (group[j] == g) {
                        offsets.push_back(prediction->distances[j] - shaped[j]);
                    }
                }
            }
            std::nth_element(offsets.begin(), offsets.begin() + static_cast<long>(offsets.size()/2), offsets.end());
            const double offset = offsets[offsets.size()/2];
            if (shaped[i] + offset > 0.0) {
                prediction->shapedDistances[i] = shaped[i] + offset;
            }
        }
    }
}
