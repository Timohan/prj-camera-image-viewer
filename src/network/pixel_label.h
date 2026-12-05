#ifndef PIXEL_LABEL_H
#define PIXEL_LABEL_H

#include <cmath>
#include <cstdint>

/*!
 * \brief PixelLabel
 * what the training knows about a pixel: its distance is in the distance loss, the sky output learns
 * sky against not sky from every pixel that is not ignored (padding and pixels that see nothing are ignored)
 */
enum PixelLabel : uint8_t {
    PixelIgnore = 0,
    PixelDistance = 1,
    PixelSky = 2
};

// sky loss (binary cross-entropy of the sky output) is multiplied by this before it is added to the distance loss
#define SKY_LOSS_WEIGHT     1.0f

// surface outputs of every pixel: normal x/y/z of the surface in the camera (x right, y down, z forward, the normal is
// turned toward the camera) and the logits that the pixel is on the same surface (object) as its right neighbour and
// as its lower neighbour. Neighbours on the same surface can be joined to triangles, others are edges.
#define SURFACE_OUTPUT_COUNT    5
#define SURFACE_RIGHT           3
#define SURFACE_DOWN            4
// cross-camera loss of the joint model (CudaVisionTransformer): the predicted point of a distance pixel of camera A
// (along its ray) is projected into every other camera B of the scene, the predicted distance of B there (bilinear) must
// be the distance of the point from B (normalized logarithms, Huber loss). Only points that B sees are compared: the
// true point projected into B hits a pixel with the true distance within CROSS_CAMERA_VISIBLE (logarithm), and the four
// pixels of the bilinear sample are distance pixels without a depth jump between them (with the setting crossPredicted
// the predicted distances and sky decide instead, so it works also without true distances).
// The loss is multiplied by the weight of the training (crossWeight, default CROSS_CAMERA_LOSS_WEIGHT) for every pair of
// cameras before it is added to the distance loss.
#define CROSS_CAMERA_LOSS_WEIGHT    0.25f
#define CROSS_CAMERA_VISIBLE        0.02f

// squared error of the normal and binary cross-entropy of the connections are multiplied by these
// before they are added to the distance loss
#define NORMAL_LOSS_WEIGHT      0.1f
#define CONNECTION_LOSS_WEIGHT  0.1f
// connection target of a pixel that has no target
#define CONNECTION_IGNORE       -1

// the same functions are used on the CPU and in the CUDA kernels
#ifdef __CUDACC__
#define PIXEL_LABEL_FUNCTION    __host__ __device__ inline
#else
#define PIXEL_LABEL_FUNCTION    inline
#endif

/*!
 * \brief connectionTarget
 * \param label, neighbourLabel PixelLabel of the pixel and of its neighbour, PixelIgnore if the neighbour is outside
 * \param surface, neighbourSurface surface numbers of the creator
 * \return 1 if the pixel and its neighbour are on the same surface, 0 if the neighbour is another surface or the sky,
 * CONNECTION_IGNORE if the pixel has no surface or the neighbour is not known
 */
PIXEL_LABEL_FUNCTION int connectionTarget(uint8_t label, uint8_t neighbourLabel, int32_t surface, int32_t neighbourSurface)
{
    if (label != PixelDistance || neighbourLabel == PixelIgnore) {
        return CONNECTION_IGNORE;
    }
    return neighbourLabel == PixelDistance && surface == neighbourSurface ? 1 : 0;
}

/*!
 * \brief surfacePixelLoss
 * NORMAL_LOSS_WEIGHT*squared error of the normal + CONNECTION_LOSS_WEIGHT*binary cross-entropy of the connections
 * \param values SURFACE_OUTPUT_COUNT outputs of the pixel
 * \param normal correct normal of the pixel, nullptr if the pixel has no surface (only the connections are learned)
 * \param right, down connectionTarget() of the right and the lower neighbour
 * \param gradient returns SURFACE_OUTPUT_COUNT derivatives of the loss
 * \return loss
 */
PIXEL_LABEL_FUNCTION float surfacePixelLoss(const float *values, const float *normal, int right, int down, float *gradient)
{
    float loss = 0.0f;
    for (int i=0;i<3;i++) {
        const float error = normal ? values[i] - normal[i] : 0.0f;
        loss += NORMAL_LOSS_WEIGHT*error*error;
        gradient[i] = NORMAL_LOSS_WEIGHT*2.0f*error;
    }
    const int targets[2] = { right, down };
    for (int i=0;i<2;i++) {
        const int output = i == 0 ? SURFACE_RIGHT : SURFACE_DOWN;
        if (targets[i] == CONNECTION_IGNORE) {
            gradient[output] = 0.0f;
            continue;
        }
        // loss = log(1 + exp(z)) - y*z, its derivative is sigmoid(z) - y
        const float z = values[output];
        const float y = static_cast<float>(targets[i]);
        loss += CONNECTION_LOSS_WEIGHT*(fmaxf(z, 0.0f) - z*y + log1pf(expf(-fabsf(z))));
        gradient[output] = CONNECTION_LOSS_WEIGHT*(1.0f/(1.0f + expf(-z)) - y);
    }
    return loss;
}

// distance loss of the pixels at most EDGE_RADIUS pixels (also diagonally) from a depth jump is multiplied by the edge
// weight (VisionTransformer::setEdgeWeight()), most of the distance error is at the edges of the objects. A depth jump
// is between two neighbour PixelDistance pixels whose distances differ more than EDGE_JUMP (relative).
#define EDGE_RADIUS             3
#define EDGE_JUMP               0.15f

/*!
 * \brief edgePixelWeight
 * \param target height x width targets (normalized logarithms of the distances)
 * \param labels height x width PixelLabel values
 * \param x, y pixel
 * \param jump logarithm of 1 + EDGE_JUMP in the units of the targets
 * \param weight weight of the edge pixels
 * \return weight if the pixel is at most EDGE_RADIUS pixels from a pixel of a depth jump, else 1
 */
PIXEL_LABEL_FUNCTION float edgePixelWeight(const float *target, const uint8_t *labels, int width, int height, int x, int y,
                                           float jump, float weight)
{
    if (weight == 1.0f) {
        return 1.0f;
    }
    const int top = y > EDGE_RADIUS ? y - EDGE_RADIUS : 0;
    const int bottom = y + EDGE_RADIUS < height ? y + EDGE_RADIUS : height - 1;
    const int left = x > EDGE_RADIUS ? x - EDGE_RADIUS : 0;
    const int right = x + EDGE_RADIUS < width ? x + EDGE_RADIUS : width - 1;
    for (int ny=top;ny<=bottom;ny++) {
        for (int nx=left;nx<=right;nx++) {
            const int i = ny*width + nx;
            if (labels[i] != PixelDistance) {
                continue;
            }
            // the neighbours on the left, right, above and below
            const int neighbours[4] = { nx > 0 ? i - 1 : -1, nx + 1 < width ? i + 1 : -1,
                                        ny > 0 ? i - width : -1, ny + 1 < height ? i + width : -1 };
            for (int n=0;n<4;n++) {
                if (neighbours[n] >= 0 && labels[neighbours[n]] == PixelDistance
                    && fabsf(target[i] - target[neighbours[n]]) > jump) {
                    return weight;
                }
            }
        }
    }
    return 1.0f;
}

// two distances of a pixel (VisionTransformer::Config::twoDistances): the near distance is the first output and the far
// distance is near + softplus(second output), so the far one is never nearer. The loss of the one that is nearer to the
// target is learned fully and the other one is multiplied by OTHER_DISTANCE_WEIGHT, so at an edge the near distance can
// learn the near surface and the far distance the far surface instead of their mean, the choice logit learns which
// surface the pixel is on
#define OTHER_DISTANCE_WEIGHT   0.2f
// binary cross-entropy of the choice is multiplied by this and by min(1, (far - near)/CHOICE_DIFFERENCE),
// the choice does not matter when both distances are the same
#define CHOICE_LOSS_WEIGHT      0.1f
#define CHOICE_DIFFERENCE       0.05f
// starting bias of the gap output, the far distance starts softplus(-2) = 0.13 farther than the near distance
#define FAR_GAP_INIT            -2.0f

/*!
 * \brief distanceLoss
 * \param error output - target
 * \param delta 0: squared error, > 0: Huber loss, error^2 up to delta, then delta*(2*|error| - delta)
 * \param gradient returns the derivative of the loss
 * \return loss
 */
PIXEL_LABEL_FUNCTION float distanceLoss(float error, float delta, float *gradient)
{
    if (delta <= 0.0f || fabsf(error) <= delta) {
        *gradient = 2.0f*error;
        return error*error;
    }
    *gradient = error > 0.0f ? 2.0f*delta : -2.0f*delta;
    return delta*(2.0f*fabsf(error) - delta);
}

/*!
 * \brief farDistance
 * \param near the near distance (first output)
 * \param gap second output, far - near = softplus(gap) = log(1 + exp(gap)) > 0
 */
PIXEL_LABEL_FUNCTION float farDistance(float near, float gap)
{
    return near + fmaxf(gap, 0.0f) + log1pf(expf(-fabsf(gap)));
}

/*!
 * \brief chosenDistance
 * \return near distance if the choice logit is above 0 (probability above 0.5), else the far distance
 */
PIXEL_LABEL_FUNCTION float chosenDistance(float near, float gap, float choice)
{
    return choice > 0.0f ? near : farDistance(near, gap);
}

/*!
 * \brief twoDistanceLoss
 * loss of the two distances and the choice logit of a PixelDistance pixel: distanceLoss() of the distance that is
 * nearer to the target, OTHER_DISTANCE_WEIGHT*distanceLoss() of the other one and the weighted binary cross-entropy
 * of the choice
 * \param near, gap first and second output, see farDistance()
 * \param choice logit that the near distance is right
 * \param target correct distance
 * \param delta Huber delta of distanceLoss()
 * \param gradient returns the derivatives of the loss by near, gap and choice
 * \return loss
 */
PIXEL_LABEL_FUNCTION float twoDistanceLoss(float near, float gap, float choice, float target, float delta, float *gradient)
{
    const float far = farDistance(near, gap);
    float nearGradient, farGradient;
    const float nearLoss = distanceLoss(near - target, delta, &nearGradient);
    const float farLoss = distanceLoss(far - target, delta, &farGradient);
    const bool nearRight = nearLoss <= farLoss;
    float loss;
    if (nearRight) {
        loss = nearLoss + OTHER_DISTANCE_WEIGHT*farLoss;
        farGradient *= OTHER_DISTANCE_WEIGHT;
    } else {
        loss = farLoss + OTHER_DISTANCE_WEIGHT*nearLoss;
        nearGradient *= OTHER_DISTANCE_WEIGHT;
    }
    // far = near + softplus(gap), the derivative of softplus is sigmoid
    gradient[0] = nearGradient + farGradient;
    gradient[1] = farGradient/(1.0f + expf(-gap));
    // loss = log(1 + exp(z)) - y*z, its derivative is sigmoid(z) - y, the weight has no gradient
    const float weight = CHOICE_LOSS_WEIGHT*fminf(1.0f, (far - near)/CHOICE_DIFFERENCE);
    const float y = nearRight ? 1.0f : 0.0f;
    loss += weight*(fmaxf(choice, 0.0f) - choice*y + log1pf(expf(-fabsf(choice))));
    gradient[2] = weight*(1.0f/(1.0f + expf(-choice)) - y);
    return loss;
}

// object outputs of every pixel (VisionTransformer::Config::objectOutput): OBJECT_CLASS_COUNT logits of the class of
// the object of the pixel (ground, unknown object (cube, ball, cylinder, cone), sedan, SUV, sports car, man, woman,
// child, the sky has the sky output), then of a car or a person: the center of its box in the camera (x right, y down,
// z forward, in OBJECT_CENTER_SCALE m), its heading in the camera (cos and sin of the angle from the forward of the
// camera to the front of the object, positive toward x, around the y axis of the camera) and the logarithms of the
// sizes of its box (m). The box gives the type, the size, the place and the heading of the car or the person.
#define OBJECT_CLASS_COUNT      8
#define OBJECT_FIRST_BOX_CLASS  2       // classes from the sedan have the box values
#define OBJECT_CENTER           OBJECT_CLASS_COUNT
#define OBJECT_HEADING          (OBJECT_CENTER + 3)
#define OBJECT_SIZE             (OBJECT_HEADING + 2)
#define OBJECT_OUTPUT_COUNT     (OBJECT_SIZE + 3)
#define OBJECT_CENTER_SCALE     10.0f
// with the object ids (VisionTransformer::Config::objectIds) every pixel has more object outputs after them: of a car
// or a person the center of its box in the rig coordinates (x, y, z, in OBJECT_CENTER_SCALE m, worldToRig()) and its
// heading in them (cos and sin of the yaw of the objects file, 0 is forward +y, positive toward +x), the same for all
// cameras that see the object,
// then OBJECT_ID_SIZE values of the id of the object (of every object that is not the ground, also the cubes, balls,
// cylinders and cones): the pixels of the same object have near ids in all cameras of a scene and the means of the
// ids of different objects are far from each other (objectIdLoss of the training, not a loss of one pixel)
#define OBJECT_WORLD_CENTER     OBJECT_OUTPUT_COUNT
// rig coordinates of the world box: the origin is the center of the cameras (mean of the camera positions) on the floor,
// x right, y forward, z up (the floor is z = 0). The world of prj-camera-image-creator is x right, y up (the floor is
// y = 0), z forward. center is the mean x and z of the camera positions of the world, all values in mm.
inline void worldToRig(const double *world, double centerX, double centerZ, double *rig)
{
    rig[0] = world[0] - centerX;
    rig[1] = world[2] - centerZ;
    rig[2] = world[1];
}
inline void rigToWorld(const double *rig, double centerX, double centerZ, double *world)
{
    world[0] = rig[0] + centerX;
    world[1] = rig[2];
    world[2] = rig[1] + centerZ;
}
#define OBJECT_WORLD_HEADING    (OBJECT_WORLD_CENTER + 3)
#define OBJECT_ID               (OBJECT_WORLD_HEADING + 2)
#define OBJECT_ID_SIZE          8
#define OBJECT_ID_OUTPUT_COUNT  (OBJECT_ID + OBJECT_ID_SIZE)
// count of the object outputs of a pixel
PIXEL_LABEL_FUNCTION int objectOutputCount(bool objectIds)
{
    return objectIds ? OBJECT_ID_OUTPUT_COUNT : OBJECT_OUTPUT_COUNT;
}
// object target of every surface number of an image (ImageSamples::getObjectTable()): class (-1: no target, also
// the sky), center x/y/z, heading cos/sin, logarithms of the sizes x/y/z, like the outputs, then the world center x/y/z
// in the rig coordinates (worldToRig(), in OBJECT_CENTER_SCALE m), world heading cos/sin and 1 if the world values are targets (0 in a mirrored image)
#define OBJECT_TABLE_VALUES     15
#define OBJECT_TABLE_WORLD      9
#define OBJECT_TABLE_WORLD_VALID 14
#define OBJECT_TABLE_SIZE       256     // surface numbers of an image that have targets, larger ones have none
// cross-entropy of the class, Huber loss of the center and squared errors of the heading and the sizes are
// multiplied by these before they are added to the distance loss
#define OBJECT_CLASS_LOSS_WEIGHT    0.1f
#define OBJECT_CENTER_LOSS_WEIGHT   0.1f
#define OBJECT_HEADING_LOSS_WEIGHT  0.05f
#define OBJECT_SIZE_LOSS_WEIGHT     0.1f
#define OBJECT_CENTER_DELTA         0.1f    // Huber delta of the center, 0.1 is 1 m
// loss of the ids (objectIdLoss): the ids of a pixel are pulled to the mean of its object if they are farther than
// OBJECT_ID_PULL_MARGIN, the means of two objects of a scene are pushed apart if they are nearer than
// 2*OBJECT_ID_PUSH_MARGIN, every pixel has the loss of its pull and of the pushes of its object
#define OBJECT_ID_LOSS_WEIGHT       0.1f
#define OBJECT_ID_PULL_MARGIN       0.5f
#define OBJECT_ID_PUSH_MARGIN       1.5f

/*!
 * \brief objectTarget
 * \param label PixelLabel of the pixel
 * \param surface surface number of the pixel
 * \param table OBJECT_TABLE_SIZE x OBJECT_TABLE_VALUES object targets of the image, nullptr: no targets
 * \return the OBJECT_TABLE_VALUES target values of the pixel, nullptr if the pixel has no object target
 */
PIXEL_LABEL_FUNCTION const float *objectTarget(uint8_t label, int32_t surface, const float *table)
{
    if (!table || label != PixelDistance || surface < 0 || surface >= OBJECT_TABLE_SIZE) {
        return nullptr;
    }
    const float *target = table + surface*OBJECT_TABLE_VALUES;
    return target[0] >= 0.0f ? target : nullptr;
}

/*!
 * \brief objectPixelLoss
 * OBJECT_CLASS_LOSS_WEIGHT*cross-entropy of the class logits and of a car or a person also
 * OBJECT_CENTER_LOSS_WEIGHT*Huber loss of the center + OBJECT_HEADING_LOSS_WEIGHT*squared error of the heading
 * + OBJECT_SIZE_LOSS_WEIGHT*squared error of the sizes, with the object ids also of the world center and heading
 * (OBJECT_CENTER_LOSS_WEIGHT, OBJECT_HEADING_LOSS_WEIGHT) if they are targets; the ids have no loss here (objectIdLoss
 * of the training sees all pixels of the scene)
 * \param values objectOutputCount(objectIds) outputs of the pixel
 * \param target objectTarget() of the pixel, nullptr: nothing is learned
 * \param gradient returns objectOutputCount(objectIds) derivatives of the loss
 * \param objectIds true: the outputs have the world box and the ids
 * \return loss
 */
PIXEL_LABEL_FUNCTION float objectPixelLoss(const float *values, const float *target, float *gradient, bool objectIds = false)
{
    for (int i=0;i<objectOutputCount(objectIds);i++) {
        gradient[i] = 0.0f;
    }
    if (!target) {
        return 0.0f;
    }
    const int objectClass = static_cast<int>(target[0]);
    // softmax cross-entropy: loss = log(sum exp(z)) - z[class], its derivative is softmax(z) - one hot
    float largest = values[0];
    for (int i=1;i<OBJECT_CLASS_COUNT;i++) {
        largest = fmaxf(largest, values[i]);
    }
    float sum = 0.0f;
    for (int i=0;i<OBJECT_CLASS_COUNT;i++) {
        sum += expf(values[i] - largest);
    }
    float loss = OBJECT_CLASS_LOSS_WEIGHT*(logf(sum) + largest - values[objectClass]);
    for (int i=0;i<OBJECT_CLASS_COUNT;i++) {
        gradient[i] = OBJECT_CLASS_LOSS_WEIGHT*(expf(values[i] - largest)/sum - (i == objectClass ? 1.0f : 0.0f));
    }
    if (objectClass < OBJECT_FIRST_BOX_CLASS) {
        return loss;
    }
    for (int i=0;i<3;i++) {
        float g;
        loss += OBJECT_CENTER_LOSS_WEIGHT*distanceLoss(values[OBJECT_CENTER + i] - target[1 + i], OBJECT_CENTER_DELTA, &g);
        gradient[OBJECT_CENTER + i] = OBJECT_CENTER_LOSS_WEIGHT*g;
    }
    for (int i=0;i<2;i++) {
        const float error = values[OBJECT_HEADING + i] - target[4 + i];
        loss += OBJECT_HEADING_LOSS_WEIGHT*error*error;
        gradient[OBJECT_HEADING + i] = OBJECT_HEADING_LOSS_WEIGHT*2.0f*error;
    }
    for (int i=0;i<3;i++) {
        const float error = values[OBJECT_SIZE + i] - target[6 + i];
        loss += OBJECT_SIZE_LOSS_WEIGHT*error*error;
        gradient[OBJECT_SIZE + i] = OBJECT_SIZE_LOSS_WEIGHT*2.0f*error;
    }
    if (objectIds && target[OBJECT_TABLE_WORLD_VALID] > 0.5f) {
        for (int i=0;i<3;i++) {
            float g;
            loss += OBJECT_CENTER_LOSS_WEIGHT*distanceLoss(values[OBJECT_WORLD_CENTER + i] - target[OBJECT_TABLE_WORLD + i],
                                                           OBJECT_CENTER_DELTA, &g);
            gradient[OBJECT_WORLD_CENTER + i] = OBJECT_CENTER_LOSS_WEIGHT*g;
        }
        for (int i=0;i<2;i++) {
            const float error = values[OBJECT_WORLD_HEADING + i] - target[OBJECT_TABLE_WORLD + 3 + i];
            loss += OBJECT_HEADING_LOSS_WEIGHT*error*error;
            gradient[OBJECT_WORLD_HEADING + i] = OBJECT_HEADING_LOSS_WEIGHT*2.0f*error;
        }
    }
    return loss;
}

// sub-surface outputs of every pixel (VisionTransformer::Config::subSurfaceOutput, after the object outputs), the
// sub-surfaces of network/sub_surface.h: SUB_TYPE_COUNT logits of the type of the sub-surface of the pixel (floor, side
// wall, curved wall, cone wall, round wall, ball, free-form: subsurface::Type - 1, the sky has the sky output), then
// SUB_ID_SIZE values of the id of the sub-surface (the pixels of the same sub-surface of an image have near ids, the
// means of the sub-surfaces are far from each other: the loss of the ids of the training like the object ids), then of
// a cube, ball, cylinder or cone: the axis of a cylinder or a cone (unit y axis of the object in the camera, x right,
// y down, z forward, its sign is not learned), the center of the object in the camera (in OBJECT_CENTER_SCALE m) and the
// logarithms of its half sizes (m): a cube or a ball the 3 half sizes from the largest, a cylinder or a cone the larger
// and the smaller radius and the half height. The fit of the predicted sub-surfaces (corners, angles) uses them.
#define SUB_TYPE_COUNT          7
// the types (subsurface::Type - 1)
#define SUB_TYPE_FLOOR          0
#define SUB_TYPE_SIDE_WALL      1
#define SUB_TYPE_CURVED_WALL    2
#define SUB_TYPE_CONE_WALL      3
#define SUB_TYPE_ROUND_WALL     4
#define SUB_TYPE_BALL           5
#define SUB_TYPE_FREE_FORM      6
#define SUB_TYPE                0
#define SUB_ID                  (SUB_TYPE + SUB_TYPE_COUNT)
#define SUB_ID_SIZE             8
#define SUB_AXIS                (SUB_ID + SUB_ID_SIZE)
#define SUB_CENTER              (SUB_AXIS + 3)
#define SUB_SIZE                (SUB_CENTER + 3)
#define SUB_SURFACE_OUTPUT_COUNT (SUB_SIZE + 3)
// sub-surface target of every surface number of an image (ImageSamples::getSubSurfaceTable()): the kind of the object
// (-1: no target), axis x/y/z, center x/y/z and the logarithms of the half sizes like the outputs; the face of every
// pixel (CompactImages::getFaces(), the index of subsurface::Part, SUB_FACE_NONE: none) selects the sub-surface
#define SUB_KIND_FLOOR          0
#define SUB_KIND_CUBE           1
#define SUB_KIND_BALL           2
#define SUB_KIND_CYLINDER       3
#define SUB_KIND_CONE           4
#define SUB_KIND_FREE_FORM      5
#define SUB_TABLE_KIND          0
#define SUB_TABLE_AXIS          1
#define SUB_TABLE_CENTER        4
#define SUB_TABLE_SIZES         7
#define SUB_TABLE_VALUES        10
#define SUB_TABLE_SIZE          OBJECT_TABLE_SIZE   // surface numbers of an image that have targets
#define SUB_FACES               8                   // faces of an object (subsurface::SLOTS), the instances of the ids
#define SUB_FACE_NONE           255
// cross-entropy of the type, squared error of the axis, Huber loss of the center, squared errors of the sizes and the
// loss of the ids are multiplied by these before they are added to the distance loss (the sub-surface loss)
#define SUB_TYPE_LOSS_WEIGHT    0.1f
#define SUB_AXIS_LOSS_WEIGHT    0.05f
#define SUB_CENTER_LOSS_WEIGHT  0.1f
#define SUB_SIZE_LOSS_WEIGHT    0.1f
#define SUB_ID_LOSS_WEIGHT      0.1f

/*!
 * \brief subSurfaceType
 * \param kind SUB_KIND_* of the object of the pixel
 * \param face face of the pixel (subsurface::Part::index)
 * \return type of the sub-surface 0..SUB_TYPE_COUNT - 1 (subsurface::Type - 1), -1 if none
 */
PIXEL_LABEL_FUNCTION int subSurfaceType(int kind, int face)
{
    switch (kind) {
    case SUB_KIND_FLOOR: return SUB_TYPE_FLOOR;
    case SUB_KIND_CUBE: return SUB_TYPE_SIDE_WALL;
    case SUB_KIND_BALL: return SUB_TYPE_BALL;
    case SUB_KIND_CYLINDER: return face == 0 ? SUB_TYPE_CURVED_WALL : SUB_TYPE_ROUND_WALL;
    case SUB_KIND_CONE: return face == 0 ? SUB_TYPE_CONE_WALL : SUB_TYPE_ROUND_WALL;
    case SUB_KIND_FREE_FORM: return SUB_TYPE_FREE_FORM;
    default: return -1;
    }
}

/*!
 * \brief subSurfaceTarget
 * \param label PixelLabel of the pixel
 * \param surface surface number of the pixel
 * \param face face of the pixel, SUB_FACE_NONE: none
 * \param table SUB_TABLE_SIZE x SUB_TABLE_VALUES sub-surface targets of the image, nullptr: no targets
 * \return the SUB_TABLE_VALUES target values of the object of the pixel, nullptr if the pixel has no sub-surface target
 */
PIXEL_LABEL_FUNCTION const float *subSurfaceTarget(uint8_t label, int32_t surface, uint8_t face, const float *table)
{
    if (!table || label != PixelDistance || surface < 0 || surface >= SUB_TABLE_SIZE || face == SUB_FACE_NONE) {
        return nullptr;
    }
    const float *target = table + surface*SUB_TABLE_VALUES;
    return target[SUB_TABLE_KIND] >= 0.0f ? target : nullptr;
}

/*!
 * \brief subSurfacePixelLoss
 * SUB_TYPE_LOSS_WEIGHT*cross-entropy of the type logits, of a cube, ball, cylinder or cone also
 * SUB_CENTER_LOSS_WEIGHT*Huber loss of the center + SUB_SIZE_LOSS_WEIGHT*squared error of the sizes and of a cylinder or
 * a cone SUB_AXIS_LOSS_WEIGHT*squared error of the axis (to the target or its opposite, the nearer one); the ids have no
 * loss here (the loss of the ids of the training sees all pixels of the image)
 * \param values SUB_SURFACE_OUTPUT_COUNT outputs of the pixel
 * \param target subSurfaceTarget() of the pixel, nullptr: nothing is learned
 * \param face face of the pixel
 * \param gradient returns SUB_SURFACE_OUTPUT_COUNT derivatives of the loss
 * \return loss
 */
PIXEL_LABEL_FUNCTION float subSurfacePixelLoss(const float *values, const float *target, uint8_t face, float *gradient)
{
    for (int i=0;i<SUB_SURFACE_OUTPUT_COUNT;i++) {
        gradient[i] = 0.0f;
    }
    if (!target) {
        return 0.0f;
    }
    const int kind = static_cast<int>(target[SUB_TABLE_KIND]);
    const int type = subSurfaceType(kind, face);
    if (type < 0) {
        return 0.0f;
    }
    float largest = values[SUB_TYPE];
    for (int i=1;i<SUB_TYPE_COUNT;i++) {
        largest = fmaxf(largest, values[SUB_TYPE + i]);
    }
    float sum = 0.0f;
    for (int i=0;i<SUB_TYPE_COUNT;i++) {
        sum += expf(values[SUB_TYPE + i] - largest);
    }
    float loss = SUB_TYPE_LOSS_WEIGHT*(logf(sum) + largest - values[SUB_TYPE + type]);
    for (int i=0;i<SUB_TYPE_COUNT;i++) {
        gradient[SUB_TYPE + i] = SUB_TYPE_LOSS_WEIGHT*(expf(values[SUB_TYPE + i] - largest)/sum - (i == type ? 1.0f : 0.0f));
    }
    if (kind == SUB_KIND_FLOOR || kind == SUB_KIND_FREE_FORM) {
        return loss;
    }
    for (int i=0;i<3;i++) {
        float g;
        loss += SUB_CENTER_LOSS_WEIGHT*distanceLoss(values[SUB_CENTER + i] - target[SUB_TABLE_CENTER + i],
                                                    OBJECT_CENTER_DELTA, &g);
        gradient[SUB_CENTER + i] = SUB_CENTER_LOSS_WEIGHT*g;
        const float error = values[SUB_SIZE + i] - target[SUB_TABLE_SIZES + i];
        loss += SUB_SIZE_LOSS_WEIGHT*error*error;
        gradient[SUB_SIZE + i] = SUB_SIZE_LOSS_WEIGHT*2.0f*error;
    }
    if (kind == SUB_KIND_CYLINDER || kind == SUB_KIND_CONE) {
        // the axis has no direction: the error to the nearer of the target and its opposite
        float plus = 0.0f, minus = 0.0f;
        for (int i=0;i<3;i++) {
            const float a = values[SUB_AXIS + i] - target[SUB_TABLE_AXIS + i];
            const float b = values[SUB_AXIS + i] + target[SUB_TABLE_AXIS + i];
            plus += a*a;
            minus += b*b;
        }
        const float sign = plus <= minus ? 1.0f : -1.0f;
        loss += SUB_AXIS_LOSS_WEIGHT*fminf(plus, minus);
        for (int i=0;i<3;i++) {
            gradient[SUB_AXIS + i] = SUB_AXIS_LOSS_WEIGHT*2.0f*(values[SUB_AXIS + i] - sign*target[SUB_TABLE_AXIS + i]);
        }
    }
    return loss;
}

// structure outputs of every pixel (VisionTransformer::Config::structureOutput, after the sub-surface outputs), how the
// sub-surfaces belong together:
// - OBJECT_ID_SIZE values of the id of the object of the pixel (every object that is not the ground: cubes, balls,
//   cylinders, cones, cars and people): the pixels of all faces of the same object of an image have near ids and the
//   means of different objects are far from each other (the loss of the ids of the training like the object ids of the
//   joint model, but in one image),
// - STRUCT_KIND_COUNT logits of the kind of the object of the pixel (SUB_KIND_*: floor, cube, ball, cylinder, cone,
//   free-form), so the faces of one object can agree on what it is,
// - EDGE_TYPE_COUNT logits of the edge to the right neighbour and EDGE_TYPE_COUNT of the edge to the lower neighbour
//   (edgeTypeTarget()): none (the same face), fold (two faces of the same object), contact (two surfaces without a depth
//   jump, like feet or tires on the floor), front (a depth jump, the pixel is in front) and behind (the neighbour is in
//   front, or the pixel is sky).
#define STRUCT_OBJECT_ID        0
#define STRUCT_KIND             (STRUCT_OBJECT_ID + OBJECT_ID_SIZE)
#define STRUCT_KIND_COUNT       6
#define STRUCT_EDGE             (STRUCT_KIND + STRUCT_KIND_COUNT)
#define EDGE_TYPE_COUNT         5
#define STRUCTURE_OUTPUT_COUNT  (STRUCT_EDGE + 2*EDGE_TYPE_COUNT)
#define EDGE_NONE               0
#define EDGE_FOLD               1
#define EDGE_CONTACT            2
#define EDGE_FRONT              3
#define EDGE_BEHIND             4
// cross-entropies of the kind and of the edges and the loss of the object ids are multiplied by these
#define STRUCT_KIND_LOSS_WEIGHT 0.1f
#define STRUCT_EDGE_LOSS_WEIGHT 0.1f
#define STRUCT_ID_LOSS_WEIGHT   0.1f

/*!
 * \brief edgeTypeTarget
 * \param label, neighbourLabel PixelLabel of the pixel and of its neighbour (PixelIgnore if outside the image)
 * \param surface, neighbourSurface surface numbers
 * \param face, neighbourFace faces (subsurface::Part index, SUB_FACE_NONE: none)
 * \param target, neighbourTarget distance targets (normalized logarithms)
 * \param jump logarithm of 1 + EDGE_JUMP in the units of the targets
 * \return EDGE_* of the pair, -1 if it is not learned (the pixel has no distance or the neighbour is not known)
 */
PIXEL_LABEL_FUNCTION int edgeTypeTarget(uint8_t label, uint8_t neighbourLabel, int32_t surface, int32_t neighbourSurface,
                                        uint8_t face, uint8_t neighbourFace, float target, float neighbourTarget, float jump)
{
    if (label != PixelDistance || neighbourLabel == PixelIgnore) {
        return -1;
    }
    if (neighbourLabel == PixelSky) {
        return EDGE_FRONT;
    }
    if (surface == neighbourSurface) {
        return face != neighbourFace && face < SUB_FACES && neighbourFace < SUB_FACES ? EDGE_FOLD : EDGE_NONE;
    }
    if (fabsf(target - neighbourTarget) > jump) {
        return target < neighbourTarget ? EDGE_FRONT : EDGE_BEHIND;
    }
    return EDGE_CONTACT;
}

// SUB_KIND_* of the object of the pixel for the kind output, -1 if the pixel has no sub-surface target
PIXEL_LABEL_FUNCTION int structureKindTarget(const float *subTarget)
{
    return subTarget ? static_cast<int>(subTarget[SUB_TABLE_KIND]) : -1;
}

// weight*cross-entropy of count logits with the class target (gradient += its derivatives), 0 if target < 0
PIXEL_LABEL_FUNCTION float classLoss(const float *values, int count, int target, float weight, float *gradient)
{
    if (target < 0 || target >= count) {
        return 0.0f;
    }
    float largest = values[0];
    for (int i=1;i<count;i++) {
        largest = fmaxf(largest, values[i]);
    }
    float sum = 0.0f;
    for (int i=0;i<count;i++) {
        sum += expf(values[i] - largest);
    }
    for (int i=0;i<count;i++) {
        gradient[i] += weight*(expf(values[i] - largest)/sum - (i == target ? 1.0f : 0.0f));
    }
    return weight*(logf(sum) + largest - values[target]);
}

/*!
 * \brief structurePixelLoss
 * STRUCT_KIND_LOSS_WEIGHT*cross-entropy of the kind and STRUCT_EDGE_LOSS_WEIGHT*cross-entropy of the right and the lower
 * edge; the object ids have no loss here (the loss of the ids of the training sees all pixels of the image)
 * \param values STRUCTURE_OUTPUT_COUNT outputs of the pixel
 * \param kind structureKindTarget(), right, down edgeTypeTarget() of the right and the lower neighbour
 * \param gradient returns STRUCTURE_OUTPUT_COUNT derivatives of the loss
 * \return loss
 */
PIXEL_LABEL_FUNCTION float structurePixelLoss(const float *values, int kind, int right, int down, float *gradient)
{
    for (int i=0;i<STRUCTURE_OUTPUT_COUNT;i++) {
        gradient[i] = 0.0f;
    }
    float loss = classLoss(values + STRUCT_KIND, STRUCT_KIND_COUNT, kind, STRUCT_KIND_LOSS_WEIGHT, gradient + STRUCT_KIND);
    loss += classLoss(values + STRUCT_EDGE, EDGE_TYPE_COUNT, right, STRUCT_EDGE_LOSS_WEIGHT, gradient + STRUCT_EDGE);
    loss += classLoss(values + STRUCT_EDGE + EDGE_TYPE_COUNT, EDGE_TYPE_COUNT, down, STRUCT_EDGE_LOSS_WEIGHT,
                      gradient + STRUCT_EDGE + EDGE_TYPE_COUNT);
    return loss;
}

// multiple ids of the edge pixels (VisionTransformer::Config::multipleIds, after the structure outputs, or after the
// sub-surface outputs without them): a pixel on the edge of its face belongs also to the neighbour faces of the same
// object it touches (a pixel at the edge of a cube is on two side walls, at a corner on three). MULTI_ID_SLOTS slots of
// MULTI_ID_VALUES values: a logit that the slot has a neighbour face and the SUB_ID_SIZE values of the sub-surface id of
// that face (near the ids of its own pixels, SUB_ID of the sub-surface outputs). Slot 0 is the neighbour face of the most
// neighbour pixels, slot 1 the second one (a corner of three faces). A neighbour face is another face (< SUB_FACES) of
// the same surface among the 8 pixels around the pixel without a depth jump (edgeFacesTarget()).
#define MULTI_ID_PRESENT        0
#define MULTI_ID_ID             1
#define MULTI_ID_VALUES         (MULTI_ID_ID + SUB_ID_SIZE)
#define MULTI_ID_SLOTS          2
#define MULTI_ID_OUTPUT_COUNT   (MULTI_ID_SLOTS*MULTI_ID_VALUES)
// binary cross-entropy of the presence (the positive pixels have MULTI_ID_POSITIVE_WEIGHT times the weight, edge pixels
// are rare) and the pull of the id to the mean id of the neighbour face (like the pull of the ids, without the push:
// the means of the faces are pushed apart by the loss of the sub-surface ids) are multiplied by these
#define MULTI_ID_PRESENT_WEIGHT 0.1f
#define MULTI_ID_POSITIVE_WEIGHT 10.0f
#define MULTI_ID_LOSS_WEIGHT    0.1f

/*!
 * \brief edgeFacesTarget
 * the neighbour faces of the pixel x, y of an image for the multiple ids
 * \param labels, surfaces, faces, targets width x height values of the image (distance targets as logarithms in the
 *        units of jump)
 * \param table SUB_TABLE_SIZE x SUB_TABLE_VALUES sub-surface table of the image
 * \param jump the largest difference of the targets of the pixels of one edge (logarithm of 1 + EDGE_JUMP in their units)
 * \param neighbourFaces returns MULTI_ID_SLOTS faces, the face of the most neighbour pixels first
 * \return the count of neighbour faces (0..MULTI_ID_SLOTS), -1 if the pixel learns nothing (no sub-surface target)
 */
template<typename Surface>
PIXEL_LABEL_FUNCTION int edgeFacesTarget(const uint8_t *labels, const Surface *surfaces, const uint8_t *faces,
                                         const float *targets, const float *table, int width, int height, int x, int y,
                                         float jump, int *neighbourFaces)
{
    const size_t pixel = static_cast<size_t>(y)*static_cast<size_t>(width) + static_cast<size_t>(x);
    if (!subSurfaceTarget(labels[pixel], static_cast<int32_t>(surfaces[pixel]), faces[pixel], table)
        || faces[pixel] >= SUB_FACES) {
        return -1;
    }
    int counts[SUB_FACES];
    for (int f=0;f<SUB_FACES;f++) {
        counts[f] = 0;
    }
    for (int dy=-1;dy<=1;dy++) {
        for (int dx=-1;dx<=1;dx++) {
            const int nx = x + dx, ny = y + dy;
            if ((dx == 0 && dy == 0) || nx < 0 || ny < 0 || nx >= width || ny >= height) {
                continue;
            }
            const size_t n = static_cast<size_t>(ny)*static_cast<size_t>(width) + static_cast<size_t>(nx);
            if (labels[n] != PixelDistance || surfaces[n] != surfaces[pixel] || faces[n] == faces[pixel]
                || faces[n] >= SUB_FACES || fabsf(targets[n] - targets[pixel]) > jump
                || !subSurfaceTarget(labels[n], static_cast<int32_t>(surfaces[n]), faces[n], table)) {
                continue;
            }
            counts[faces[n]]++;
        }
    }
    int found = 0;
    for (int slot=0;slot<MULTI_ID_SLOTS;slot++) {
        int best = -1;
        for (int f=0;f<SUB_FACES;f++) {
            bool used = false;
            for (int s=0;s<slot;s++) {
                used = used || neighbourFaces[s] == f;
            }
            if (!used && counts[f] > 0 && (best < 0 || counts[f] > counts[best])) {
                best = f;
            }
        }
        neighbourFaces[slot] = best;
        found += best >= 0 ? 1 : 0;
    }
    return found;
}

// MULTI_ID_PRESENT_WEIGHT*binary cross-entropy of the presence logit of a slot (gradient = its derivative), the positive
// pixels have MULTI_ID_POSITIVE_WEIGHT times the weight
PIXEL_LABEL_FUNCTION float multiIdPresenceLoss(float logit, bool present, float *gradient)
{
    const float weight = MULTI_ID_PRESENT_WEIGHT*(present ? MULTI_ID_POSITIVE_WEIGHT : 1.0f);
    const float probability = 1.0f/(1.0f + expf(-logit));
    *gradient = weight*(probability - (present ? 1.0f : 0.0f));
    // log(1 + exp(-|z|)) + max(z, 0) - z*target, stable for large logits
    return weight*(logf(1.0f + expf(-fabsf(logit))) + fmaxf(logit, 0.0f) - (present ? logit : 0.0f));
}

// touch rule of the multiple ids (the user's step 12, ImageTrainer::Settings::touchRule): an edge pixel whose slot names
// face B must touch a pixel whose own predicted face is B. The own sub-surface ids form a partition of the image whose
// borders are always thin, so the rule ties the marks to them: a mark 2-3 pixels inside a face has no neighbour of the
// named face and is pushed away, and a mark that names its own face (an outline) too. A neighbour is of another face if
// its own id is farther than MULTI_ID_TOUCH_FACE from the own id of the pixel; the slot is supported by it if the slot id
// is within OBJECT_ID_PULL_MARGIN of its own id (no support from MULTI_ID_TOUCH_FACE on, linear between). The loss of a
// slot is MULTI_ID_TOUCH_WEIGHT*sigmoid(presence)*(1 - support of the best neighbour): it lowers the presence and pulls
// the slot id to the id of the nearest neighbour of another face; the own ids get no gradient from it (their loss is
// the loss of the sub-surface ids).
#define MULTI_ID_TOUCH_WEIGHT   0.1f
#define MULTI_ID_TOUCH_FACE     OBJECT_ID_PUSH_MARGIN

/*!
 * \brief multiIdTouchLoss
 * \param slot MULTI_ID_VALUES values of the slot (presence logit and id)
 * \param own SUB_ID_SIZE values of the own sub-surface id of the pixel
 * \param neighbourIds own sub-surface ids (SUB_ID_SIZE values) of the neighbours, nullptr for a neighbour without an id
 * \param neighbourCount count of neighbourIds
 * \param gradient adds the derivatives of the loss by the MULTI_ID_VALUES values of the slot
 * \return loss
 */
PIXEL_LABEL_FUNCTION float multiIdTouchLoss(const float *slot, const float *own, const float *const *neighbourIds,
                                            int neighbourCount, float *gradient)
{
    // the neighbour of another face nearest to the slot id
    int best = -1;
    float bestDistance = 0.0f;
    for (int n=0;n<neighbourCount;n++) {
        const float *id = neighbourIds[n];
        if (!id) {
            continue;
        }
        float faceSquared = 0.0f, slotSquared = 0.0f;
        for (int i=0;i<SUB_ID_SIZE;i++) {
            faceSquared += (id[i] - own[i])*(id[i] - own[i]);
            slotSquared += (slot[MULTI_ID_ID + i] - id[i])*(slot[MULTI_ID_ID + i] - id[i]);
        }
        if (faceSquared <= MULTI_ID_TOUCH_FACE*MULTI_ID_TOUCH_FACE) {
            continue;
        }
        const float distance = sqrtf(slotSquared);
        if (best < 0 || distance < bestDistance) {
            best = n;
            bestDistance = distance;
        }
    }
    const float span = MULTI_ID_TOUCH_FACE - OBJECT_ID_PULL_MARGIN;
    const float violation = best < 0 ? 1.0f : fminf(1.0f, fmaxf(0.0f, (bestDistance - OBJECT_ID_PULL_MARGIN)/span));
    if (violation <= 0.0f) {
        return 0.0f;
    }
    const float probability = 1.0f/(1.0f + expf(-slot[MULTI_ID_PRESENT]));
    gradient[MULTI_ID_PRESENT] += MULTI_ID_TOUCH_WEIGHT*probability*(1.0f - probability)*violation;
    if (best >= 0 && violation < 1.0f && bestDistance > 0.0f) {
        const float *id = neighbourIds[best];
        for (int i=0;i<SUB_ID_SIZE;i++) {
            gradient[MULTI_ID_ID + i] += MULTI_ID_TOUCH_WEIGHT*probability*(slot[MULTI_ID_ID + i] - id[i])/(span*bestDistance);
        }
    }
    return MULTI_ID_TOUCH_WEIGHT*probability*violation;
}

// object coordinates of the cars and the people (step 9, VisionTransformer::Config::objectCoordinates, the last values of
// the pixel head before the two distances): every pixel of a car or a person learns where it is on its object, the point
// of the pixel in the box of the object divided by the size of the box (about -0.5..0.5: x to the right of the object, y
// up, z to its front), like a 3D model of the cars and the people that the network must match to the pixels (an arm in
// front of the body is still the person, a wheel is at a bottom corner of the car). The box axes are the heading of the
// object (the box of the object outputs, around the y axis of the camera) and the up of the camera. The target is from
// the true distance of the pixel along its ray and the true box (objectTarget()).
#define OBJECT_COORD_COUNT      3
#define OBJECT_COORD_LOSS_WEIGHT 0.1f
#define OBJECT_COORD_LIMIT      1.0f    // targets are clamped to -1..1 (a pixel just outside of its box)
// values of a pixel of the evaluation (CudaVisionTransformer::ImageSubSurfaces::objectCoords): the coordinates, then the
// OBJECT_OUTPUT_COUNT object values of the pixel (its class and box)
#define OBJECT_COORD_PIXEL_VALUES   (OBJECT_COORD_COUNT + OBJECT_OUTPUT_COUNT)

/*!
 * \brief objectCoordinateTarget
 * \param ray unit ray of the pixel in the camera (x right, y down, z forward)
 * \param meters true distance of the pixel along the ray
 * \param target objectTarget() of the pixel (class, center, heading cos/sin, logarithms of the sizes)
 * \param coordinates returns OBJECT_COORD_COUNT values
 * \return false if the pixel has no object coordinates (not a car or a person)
 */
PIXEL_LABEL_FUNCTION bool objectCoordinateTarget(const float *ray, float meters, const float *target, float *coordinates)
{
    if (!target || static_cast<int>(target[0]) < OBJECT_FIRST_BOX_CLASS) {
        return false;
    }
    float offset[3];
    for (int i=0;i<3;i++) {
        offset[i] = meters*ray[i] - OBJECT_CENTER_SCALE*target[1 + i];
    }
    // front of the object (cos, sin of the heading: the angle from the forward of the camera toward x) and its right
    const float front[3] = { target[5], 0.0f, target[4] };
    const float right[3] = { target[4], 0.0f, -target[5] };
    const float local[3] = { offset[0]*right[0] + offset[2]*right[2], -offset[1], offset[0]*front[0] + offset[2]*front[2] };
    for (int i=0;i<3;i++) {
        coordinates[i] = fminf(OBJECT_COORD_LIMIT, fmaxf(-OBJECT_COORD_LIMIT, local[i]/expf(target[6 + i])));
    }
    return true;
}

/*!
 * \brief objectCenterByCoordinates
 * the center of the box of a car or a person from one pixel, the inverse of objectCoordinateTarget(): the point of the
 * pixel (meters along its ray) minus its object coordinates in the predicted box (the heading and the sizes of the
 * object outputs of the pixel)
 * \param ray unit ray of the pixel in the camera (x right, y down, z forward)
 * \param meters predicted distance of the pixel along the ray
 * \param coordinates OBJECT_COORD_COUNT predicted object coordinates of the pixel
 * \param values object outputs of the pixel (OBJECT_HEADING and OBJECT_SIZE are used)
 * \param center returns the center of the box in the camera (x right, y down, z forward), m
 */
PIXEL_LABEL_FUNCTION void objectCenterByCoordinates(const float *ray, float meters, const float *coordinates,
                                                    const float *values, float *center)
{
    float c = values[OBJECT_HEADING], s = values[OBJECT_HEADING + 1];
    const float length = sqrtf(c*c + s*s);
    c = length > 0.0f ? c/length : 1.0f;
    s = length > 0.0f ? s/length : 0.0f;
    // front and right of the object like objectCoordinateTarget(), the y of the coordinates is up, of the camera down
    const float front[3] = { s, 0.0f, c };
    const float right[3] = { c, 0.0f, -s };
    float local[3];
    for (int i=0;i<3;i++) {
        local[i] = coordinates[i]*expf(values[OBJECT_SIZE + i]);
    }
    for (int i=0;i<3;i++) {
        center[i] = meters*ray[i] - local[0]*right[i] - local[2]*front[i] + (i == 1 ? local[1] : 0.0f);
    }
}

// OBJECT_COORD_LOSS_WEIGHT*squared error of the object coordinates (gradient = its derivatives), 0 without a target
PIXEL_LABEL_FUNCTION float objectCoordinateLoss(const float *values, const float *coordinates, float *gradient)
{
    float loss = 0.0f;
    for (int i=0;i<OBJECT_COORD_COUNT;i++) {
        const float error = coordinates ? values[i] - coordinates[i] : 0.0f;
        loss += OBJECT_COORD_LOSS_WEIGHT*error*error;
        gradient[i] = OBJECT_COORD_LOSS_WEIGHT*2.0f*error;
    }
    return loss;
}

#endif // PIXEL_LABEL_H
