/*
 * SPDX-FileCopyrightText: 2026 SpinStudios77
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/*
 * Continuous autofocus by contrast: finds the lens position with the sharpest picture and stays there until the scene
 * changes. It gets the camera chip's sharpness values of each picture and answers with the next lens position.
 *
 * It never leaves a good place without need: a new search first looks a few steps to both sides (PROBE), and only
 * follows the sharpness (CLIMB) if one side is better. The whole range is only searched (SWEEP) when the camera
 * starts, where nearby positions look alike although there is something to see, and if the middle stays blurry while
 * everything around it is sharp: then something is close to the camera.
 *
 * It also remembers whether the lens is at a place that has been found sharp (mGood). If it isn't, everything nearby is
 * equally blurry, and a look to both sides only finds the highest value of the noise. Then the whole range is
 * searched, also for things that look plain or black.
 */
class FocusSearch {
public:
    /* The sharpness values: rows x columns over the picture. */
    static const int COLUMNS = 18, ROWS = 14;
    /* Answer of picture(): leave the lens where it is. */
    static const int KEEP = -1;
    /* What status() returns, the numbers the camera program expects. */
    enum Status { CHANGED = 1, SEARCHING = 2, FOCUSED = 3, SEARCHING_ONCE = 32, FOUND_ONCE = 48, FAILED_ONCE = 64 };
    /* What it is doing. */
    enum Phase { WAIT, SWEEP, PROBE, CLIMB, SETTLE, WATCH };
    /*
     * What the exposure control saw of the same picture; it has a coarse look at things even if they are blurry.
     * light: brightness, 0 if it isn't known. texture/around: how much there is to see in the middle (or at the
     * tapped place) and around it, 0 for something plain, less than 0 if it isn't known.
     */
    struct View {
        float light = 0, texture = -1, around = -1;
    };

    /*
     * Brief: say how far the lens can go.
     * Params: far/near - lens positions for infinity and for the closest distance.
     * Returns: nothing.
     */
    void range(int far, int near) {
        mLow = far - BEYOND_FAR;
        mHigh = near + BEYOND_NEAR;
        mFar = far;
    }

    /*
     * Brief: start over.
     * Params: far/near - see range(); lens - where it is now; sweep -
     *         true to search the whole range first; once - true to focus only once and quickly, like after a tap,
     *         false to follow the scene.
     * Returns: nothing.
     */
    void start(int far, int near, int lens, bool sweep, bool once = false) {
        range(far, near);
        /* It's no longer known to be sharp if it looks different now. */
        const bool same = mPhase != WATCH || (mSmooth > 0.6f * mReference && mSmooth < 1.7f * mReference);
        mGood = mGood && same && !sweep && lens == mLens && (mPhase == WATCH || mPhase == SETTLE);
        mTries = 0;
        mLens = lens;
        for (int &h : mHistory)
            h = lens;
        mPictures = 0;
        mReference = 0;
        mNeedSweep = sweep;
        mOnce = once;
        mSilent = false;
        wait();
    }

    /*
     * Brief: the app asks once more for the focus on the same place, as camera apps do when the shutter is pressed. The lens
     *        is right already: it stays, or looks a little to both sides if that was a while ago or found nothing. But it can also
     *        be a second tap there, after the phone was turned to something else: nothing tells the two apart but the picture.
     * Params: none.
     * Returns: false if it looks different there now, so that start() is needed.
     */
    bool again() {
        mSilent = false;
        if (mPhase != WATCH && mPhase != SETTLE)
            return true;    /* still searching */
        if (mPhase == WATCH && (mTurned || mSmooth < 0.6f * mReference || mSmooth > 1.7f * mReference))
            return false;
        const bool quick = mFound && (mPhase == SETTLE || mInPhase * mInterval < FRESH);
        wait(true);
        mQuick = quick;
        return true;
    }

    /*
     * Brief: a photo is being taken: end a search at the best place so far and don't move from there. To be called instead of
     *        picture().
     * Params: none.
     * Returns: where the lens should go, or KEEP.
     */
    int hold() {
        if (mPhase == WATCH || mPhase == SETTLE)
            return KEEP;
        const int before = mLens;
        float best = 0, least = 0;
        const float p = mCount >= 3 ? peak(&best, &least) : 0;
        if (mCount >= 3 && best > 1.2f * least)
            settle(p);
        else
            settle((float)(mPhase == SWEEP ? mBefore : mPhase == PROBE ? mBase : mLens), mFound);
        mDisturbed = false;
        return mLens == before ? KEEP : mLens;
    }

    /*
     * Brief: take in one picture.
     * Params: grid - its COLUMNS x ROWS sharpness values; seconds - time since the last picture; view - see there.
     * Returns: where the lens should go, or KEEP.
     */
    int picture(const uint32_t *grid, float seconds, const View &view) {
        mView = view;
        mRaw = measure(grid);
        /* More light makes the same picture "sharper"; that must not look like a better lens position or another scene. */
        const float dim = view.light > 0 ? powf(1000 / fmaxf(view.light, 20), LIGHT_POWER) : 1;
        const float f = mRaw * dim;
        mMiddle *= dim;
        /* How much the values jitter while the lens rests: noise, and the hand. */
        bool rests = mPictures > HISTORY;
        for (int h : mHistory)
            rests = rests && h == mLens;
        if (rests) {
            mNoise += (fminf(0.2f, 1.25f * fabsf(f - mLast) / (f + mLast)) - mNoise) * 0.08f;
            mShapeNoise += (fminf(0.6f, distance(mShape, mLastShape)) - mShapeNoise) * 0.08f;
        }
        const int before = mLens;
        if (seconds > 0.005f && seconds < 0.5f)
            mInterval += (seconds - mInterval) / 4;
        mSlow = mInterval > 0.045f;
        /* This picture was taken with the lens where it was told to go DELAY pictures ago. If there are few
         * pictures per second, half of it was taken when it had moved on already. */
        int at = mHistory[(mPictures + HISTORY - DELAY) % HISTORY];
        if (mSlow)
            at = (at + mHistory[(mPictures + HISTORY - DELAY + 1) % HISTORY] + 1) / 2;
        mPictures++;
        mInPhase++;
        if (mPhase == WAIT)
            mSearchLight = view.light;
        else if (mPhase != WATCH && mPhase != SETTLE && !mOnce && view.light > 0 && mSearchLight > 0)
            mDisturbed = mDisturbed || view.light > MOVED * mSearchLight || view.light * MOVED < mSearchLight;
        switch (mPhase) {
        case WAIT: onWait(f); break;
        case SWEEP: onSweep(f, at); break;
        case PROBE: onProbe(f, at); break;
        case CLIMB: onClimb(f, at); break;
        case SETTLE: onSettle(f, at); break;
        case WATCH: onWatch(f); break;
        }
        mLast = f;
        mPast[mPictures % HISTORY] = f;
        for (int i = 0; i < CELLS; i++)
            mLastShape[i] = mShape[i];
        mHistory[(mPictures + HISTORY - 1) % HISTORY] = mLens;
        return mLens == before ? KEEP : mLens;
    }

    /* Returns the state for the camera program. */
    Status status() const {
        const bool there = mPhase == WATCH || mPhase == SETTLE;
        if (mOnce && mSilent)
            return FOUND_ONCE;      /* nobody has asked for this one */
        if (mOnce)
            return !there ? SEARCHING_ONCE : mFound ? FOUND_ONCE : FAILED_ONCE;
        return there ? FOCUSED : mPhase == WAIT ? CHANGED : SEARCHING;
    }
    /* Returns the current phase, the lens position, the last sharpness, how often everything was searched. */
    Phase phase() const { return mPhase; }
    int lens() const { return mLens; }
    float sharpness() const { return mLast; }
    int sweeps() const { return mSweeps; }
    /* Returns how much the values jitter, and whether the lens is at a place that was found sharp; for tests. */
    float noise() const { return mNoise; }
    bool good() const { return mGood; }

private:
    static const int HISTORY = 8;
    static const int DELAY = 2;             /* pictures until a new lens position shows */
    static const int CALM = 5;              /* wait at least that many pictures */
    static const int CELLS = COLUMNS * ROWS;
    /* Search range: a little beyond the factory's values, as they depend on temperature and on how the phone is held. */
    static const int BEYOND_FAR = 40, BEYOND_NEAR = 20;
    /* The sharpness falls to 60 % this many lens steps from the peak (depth of field of the lens). */
    static constexpr float PEAK_WIDTH = 19;
    static const int SWEEP_STEP = 20, SWEEP_STEP_SLOW = 26;     /* slow: few pictures per second */
    static const int PROBE_STEP = 10;        /* how far a probe looks to both sides */
    static const int CLIMB_LEAST = 4, CLIMB_MOST = 14;
    static constexpr float SAME = 0.02f;    /* sharpness values that differ by less are the same */
    static constexpr float PLAIN = 1.06f;   /* at a peak or on its slope, PROBE_STEP makes more difference than that */
    static constexpr float NOTHING = 2e4f;  /* less sharpness than that is only noise: something black, a covered lens */
    static constexpr float LIGHT_POWER = 1.16f;  /* the sharpness grows with that power of the brightness (measured) */
    static constexpr float PLAIN_TEXTURE = 0.045f;  /* things with less texture than that are plain */
    /* Something close: the middle is that much less sharp than what is around it, but has that much of its texture. */
    static constexpr float CLOSE_SHARP = 0.4f, CLOSE_TEXTURE = 0.7f;
    static constexpr float CLOSE_PEAK = 0.6f;   /* a closer peak is taken if it has that share of the highest one, */
    static constexpr float CLOSE_VALLEY = 1.6f; /* and stands out that much from what lies between them */
    static constexpr float DARK = 160;          /* places darker than that are mostly noise; */
    static constexpr float DARK_PEAK = 2;       /* a peak must be that much higher than the lowest value there, */
    static constexpr float WEAK = 4 * NOTHING;  /* and also where the sharpness is that low */
    /*
     * In the dark noise is most of the value: a peak is only a fifth higher than the rest. It counts if it is higher than half of
     * all values by FAINT_PEAK and FAINT_NOISE times the jitter, and one next to it by FAINT_BESIDE, too: chance has no width.
     */
    static constexpr float FAINT_PEAK = 1.08f, FAINT_NOISE = 4, FAINT_BESIDE = 1.03f;
    static constexpr float BEND = 0.015f;   /* three values that bend more than that make a peak */
    /*
     * A real peak bends by about 0.19 between the three values of a probe, by 0.05 if there is little to see. Without a full
     * search before it, less than REAL_BEND plus REAL_NOISE times the jitter is taken for chance.
     */
    static constexpr float REAL_BEND = 0.045f, REAL_NOISE = 2;
    /* If the values bend by less than that share of the last peak, it may be gone, or is, after a second look. */
    static constexpr float DOUBT_BEND = 0.65f, LOST_BEND = 0.5f;
    /*
     * A sweep only ends before it has seen everything if the peak is that much higher than the lowest value, and if it
     * falls to STEEP of its height within three steps to each side: large blurry edges make humps that are far wider.
     */
    static constexpr float CLEAR_PEAK = 1.8f, STEEP = 0.7f;
    /* If nothing was found, it is tried again that often, later each time: things that look plain, others. */
    static const int TRIES_PLAIN = 1, TRIES = 3;
    /*
     * After a search, small changes have to wait FIRST_LOOK seconds. If looking again doesn't make the picture sharper by
     * the factor WORTH_IT, the lens stays, and the next time it has to wait twice as long, up to LAST_LOOK. Else the picture
     * would never be calm in a hand.
     */
    static constexpr float FIRST_LOOK = 2.5f, LAST_LOOK = 16, WORTH_IT = 1.12f;
    /* The same for bigger changes, if the search ended within SAME_PLACE of where it began. */
    static constexpr float FIRST_CHANGE = 0.3f, LAST_CHANGE = 5;
    /* And if it is something else altogether, see OTHER. */
    static constexpr float LATEST_OTHER = 0.8f;
    static const int SAME_PLACE = 8;
    /* If the light changes by that factor during a search, the picture was moved, and the values don't belong together. */
    static constexpr float MOVED = 1.3f;
    /* A tapped place that is black gets that many seconds to become brighter; a focus is good for FRESH seconds. */
    static constexpr float BRIGHTEN = 0.6f, FRESH = 3;
    /*
     * How differently the sharpness has to be spread over the picture so that it is something else: at a tapped place, and
     * without a tap, where it is then searched at once. There, OTHER_SHARP of the sharpness or less counts as well.
     */
    static constexpr float TURNED = 0.55f, OTHER = 0.65f, OTHER_SHARP = 0.45f;
    /*
     * After a tap the values cover only the place, PLACE_AREA of the picture, and jitter by 5 % and more. A peak is only believed
     * without a full search if it bends by ONCE_BEND, or if the search climbed there from a place with 1/ONCE_CLIMB of its
     * sharpness, and if the place has at least HALF_AS_SHARP of the sharpness that such a part of the picture usually has.
     */
    static constexpr float ONCE_BEND = 0.1f, ONCE_CLIMB = 1.15f, PLACE_AREA = 0.028f, HALF_AS_SHARP = 0.5f;
    /*
     * Towards the closest end the values rise again, though it only gets blurry there: the lens then also enlarges the picture
     * a little, and edges beside the place move into it. The highest value in the last END_PART lens steps only counts if it falls to END_STEEP of its
     * height within END_WITHIN lens steps: for something close it rises only shortly before the end. If not, a peak in between is taken that has INSIDE_PEAK of it and stands out by
     * INSIDE_VALLEY from what is between them, and by INSIDE_FAR from the other side, of which there is little for things far away.
     */
    static constexpr float END_STEEP = 0.66f, END_WITHIN = 100, END_PART = 60, INSIDE_PEAK = 0.75f, INSIDE_VALLEY = 1.15f, INSIDE_FAR = 1.05f;
    /*
     * Something closer than the lens can reach has no peak, but it gets sharper only shortly before the closest end. There it is
     * as good as it gets. The rise is even over the whole range (see above) if it's only the lens that enlarges the picture:
     * then the last part has a third of it, for something close more than ONLY_NEAR. The rise has to be that much of the values.
     */
    static constexpr float ONLY_NEAR = 0.5f, NEAR_RISE = 0.15f;
    static const int ROUNDS = 3;            /* probe and climb at most that often */
    static const int NEAR_PLACE = 100;      /* that far from infinity the lens is at something near */
    static const int SAMPLES = 64;

    /*
     * Brief: how sharp a picture is: the middle counts most.
     * Params: grid - sharpness values. Also fills mShape, the share of each cell.
     * Returns: the sharpness.
     */
    float measure(const uint32_t *grid) {
        float sum = 0, all = 0, inside = 0, outside = 0;
        for (int y = 0; y < ROWS; y++)
            for (int x = 0; x < COLUMNS; x++) {
                const float v = (float)grid[y * COLUMNS + x];
                const bool middle = x >= 6 && x < 12 && y >= 5 && y < 9, around = x >= 3 && x < 15 && y >= 3 && y < 11;
                sum += v * (middle ? 4 : around ? 1 : 0);
                (middle ? inside : outside) += v;
                all += v;
                mShape[y * COLUMNS + x] = v;
            }
        for (float &s : mShape)
            s /= all + 1;
        mMiddle = inside + 1;
        mBlurryMiddle = inside / (6 * 4) < CLOSE_SHARP * outside / (CELLS - 6 * 4);
        return sum + 1;
    }

    /*
     * Brief: how differently the sharpness is spread over two pictures, whatever their brightness.
     * Params: a/b - shares of the cells.
     * Returns: 0 (same) to 2.
     */
    static float distance(const float *a, const float *b) {
        float d = 0;
        for (int i = 0; i < CELLS; i++)
            d += fabsf(a[i] - b[i]);
        return d;
    }

    /* Brief: sharpness of an earlier picture. Params: n - how many before the last one. Returns: the sharpness. */
    float past(int n) const { return mPast[(mPictures - 1 - n + HISTORY) % HISTORY]; }

    /* Brief: move the lens. Params: p - position, gets limited to the range. Returns: nothing. */
    void go(float p) { mLens = (int)lroundf(p < mLow ? mLow : p > mHigh ? mHigh : p); }

    /*
     * Brief: whether something close to the camera is in the middle and the lens looks past it.
     * Params: none.
     * Returns: true if so.
     */
    bool close() const {
        return !mOnce && mBlurryMiddle && mMiddle < 0.5f * mMiddleReference && mView.around > 0 && mView.texture > PLAIN_TEXTURE && mView.texture > CLOSE_TEXTURE * mView.around;
    }

    /* Brief: begin a phase. Params: p - which. Returns: nothing. */
    void enter(Phase p) {
        mPhase = p;
        mInPhase = 0;
        mCalm = 0;
    }

    /*
     * Brief: wait for a calm picture, then search.
     * Params: small - only to see whether it could be a little sharper: never searches everything.
     * Returns: nothing.
     */
    void wait(bool small = false) {
        enter(WAIT);
        mSmall = small;
        mFromLens = mLens;
        mRound = 0;
        mSwept = false;
        mQuick = false;
        mDoubt = false;
        mLeast = 1e30f;
    }

    /* Brief: forget the samples of the last search. Params: none. Returns: nothing. */
    void clear() { mCount = 0; }

    /*
     * Brief: remember how sharp the picture was at a position; later values replace earlier ones.
     * Params: p - position; f - sharpness.
     * Returns: nothing.
     */
    void add(int p, float f) {
        for (int i = 0; i < mCount; i++)
            if (mAt[i] == p) {
                mValue[i] = f;
                return;
            }
        mLeast = fminf(mLeast, f);
        if (mCount < SAMPLES) {
            mAt[mCount] = p;
            mValue[mCount++] = f;
        }
    }

    /*
     * Brief: the peak of the samples: a parabola through the logarithms of the best one and its neighbours.
     * Params: best - receives the highest sharpness; least - the lowest one.
     * Returns: lens position.
     */
    float peak(float *best, float *least) const {
        int b = 0;
        *least = mValue[0];
        for (int i = 1; i < mCount; i++) {
            if (mValue[i] > mValue[b])
                b = i;
            *least = fminf(*least, mValue[i]);
        }
        *best = mValue[b];
        int l = -1, r = -1;
        for (int i = 0; i < mCount; i++) {
            if (mAt[i] < mAt[b] && (l < 0 || mAt[i] > mAt[l]))
                l = i;
            if (mAt[i] > mAt[b] && (r < 0 || mAt[i] < mAt[r]))
                r = i;
        }
        if (l < 0 || r < 0)
            return (float)mAt[b];
        const float x1 = (float)(mAt[l] - mAt[b]), x2 = (float)(mAt[r] - mAt[b]);
        const float y1 = logf(mValue[l] / mValue[b]), y2 = logf(mValue[r] / mValue[b]);
        /* y = p x^2 + q x through (0,0), (x1,y1), (x2,y2) */
        const float d = x1 * x2 * (x1 - x2);
        const float p = (x2 * y1 - x1 * y2) / d, q = (x1 * x1 * y2 - x2 * x2 * y1) / d;
        if (p >= 0)
            return (float)mAt[b];
        const float x = -q / (2 * p);
        return mAt[b] + fmaxf(x1 / 2, fminf(x2 / 2, x));
    }

    /*
     * Brief: search the whole range. When the camera starts, from the far end; else from where the lens is to the
     *        close end, and only if nothing is there the rest.
     * Params: none.
     * Returns: nothing.
     */
    void sweep() {
        const int before = mPhase == PROBE ? mBase : mLens;     /* a probe has moved it a little */
        enter(SWEEP);
        clear();
        mTop = 0;
        mSwept = true;
        mSweeps++;
        mBefore = before;
        mStep = mSlow ? SWEEP_STEP_SLOW : SWEEP_STEP;
        mFrom = mNeedSweep ? mLow : mLens;
        /* From a near place, what isn't there is farther away; else first to the near end. */
        mDown = !mNeedSweep && mLens > mFar + NEAR_PLACE;
        mRest = mDown;
        mBoth = false;
        mNeedSweep = false;
        go((float)mFrom);
    }

    /*
     * Brief: the place to focus on among the samples of a sweep: the highest peak, or a closer one that is nearly as
     *        high, as what is close is usually meant.
     * Params: best - receives the highest sharpness; least - the lowest one.
     * Returns: lens position, or -1 if the values only rise towards the closest end.
     */
    float closest(float *best, float *least) {
        const float p = peak(best, least);
        mInside = false;
        int order[SAMPLES];
        for (int i = 0; i < mCount; i++) {  /* sorted from far to close */
            int k = i;
            for (; k > 0 && mAt[order[k - 1]] > mAt[i]; k--)
                order[k] = order[k - 1];
            order[k] = i;
        }
        float valley = 1e30f;
        int found = -1;
        for (int k = 0; k < mCount; k++) {
            const int i = order[k];
            if (mAt[i] <= p + PEAK_WIDTH)
                continue;
            valley = fminf(valley, mValue[i]);
            const float before = mValue[order[k - 1]], after = k + 1 < mCount ? mValue[order[k + 1]] : mValue[i];
            if (mValue[i] >= before && mValue[i] > after && mValue[i] > CLOSE_PEAK * *best && mValue[i] > CLOSE_VALLEY * valley)
                found = k;
        }
        bool end = found < 0 && mOnce && mCount > 4 && p > mHigh - END_PART;
        for (int i = 0; i < mCount; i++)
            end = end && (mAt[i] < p - END_WITHIN || mValue[i] > END_STEEP * *best);
        if (end) {
            for (int k = 1; k < mCount - 1 && mAt[order[k]] < mHigh - END_PART; k++) {
                const float v = mValue[order[k]];
                if (v < mValue[order[k - 1]] || v < mValue[order[k + 1]] || v < INSIDE_PEAK * *best || (found >= 0 && v < mValue[order[found]]))
                    continue;
                float below = v, above = v;
                for (int i = 0; i < mCount; i++) {
                    float &side = i < k ? below : above;
                    side = fminf(side, mValue[order[i]]);
                }
                if (v > INSIDE_FAR * below && v > INSIDE_VALLEY * above)
                    found = k;
            }
            if (found < 0)
                return -1;
            *best = mValue[order[found]];
            mInside = true;
        }
        if (found < 0)
            return p;
        /* The exact place between the neighbours, as in peak(). */
        const int c = order[found], l = order[found - 1], r = found + 1 < mCount ? order[found + 1] : c;
        const float y1 = logf(mValue[l] / mValue[c]), y2 = logf(mValue[r] / mValue[c]);
        const float bend = y1 + y2;
        return mAt[c] + (bend < -0.01f ? fmaxf(-0.5f, fminf(0.5f, (y1 - y2) / (2 * bend))) * mStep : 0);
    }

    /*
     * Brief: whether the peak of a sweep is as narrow as the lens makes them.
     * Params: p - where it is; best - its sharpness.
     * Returns: true if the sharpness falls enough on each side that has been seen.
     */
    bool steep(float p, float best) const {
        float side[2] = { 1e30f, 1e30f };
        for (int i = 0; i < mCount; i++) {
            const float d = mAt[i] - p;
            if (fabsf(d) > 1.2f * mStep && fabsf(d) < 3.2f * mStep)
                side[d > 0] = fminf(side[d > 0], mValue[i]);
        }
        return (side[0] > 1e29f || side[0] < STEEP * best) && (side[1] > 1e29f || side[1] < STEEP * best) && fminf(side[0], side[1]) < STEEP * best;
    }

    /*
     * Brief: look to both sides of a place.
     * Params: p - the place; f - sharpness there if known, else 0.
     * Returns: nothing.
     */
    void probe(float p, float f) {
        enter(PROBE);
        clear();
        go(p);
        mBase = mLens;
        mSide = 0;
        mSum = 0;
        mSeen = 0;
        if (f > 0) {
            add(mBase, f);
            mSide = 1;
            go(mBase + PROBE_STEP);
        }
    }

    /* Brief: go to a place and stay. Params: p - position; found - it is sharp there. Returns: nothing. */
    void settle(float p, bool found = true) {
        enter(SETTLE);
        mFound = found;
        mBare = mBare && !found;
        if (!mSmall || found)
            mGood = found;
        go(p);
        mSum = 0;
        mSeen = 0;
    }

    /* Brief: wait until the picture is calm. Params: f - sharpness. Returns: nothing. */
    void onWait(float f) {
        /* The brightness settles over many pictures: compare the last three (this one isn't in mPast yet) with the
         * three before. A sweep only looks for the rough place, it can start earlier. */
        if (mQuick) {
            if (mInPhase >= 2)      /* the camera program has to see that there was a search */
                settle((float)mLens);
            return;
        }
        const float now = mSlow ? f + past(0) : f + past(0) + past(1);
        const float then = mSlow ? past(1) + past(2) : past(2) + past(3) + past(4);
        const bool calm = mInPhase > (mSlow ? CALM - 2 : CALM) && fabsf(now / then - 1) < (mNeedSweep ? 0.12f : 0.035f + mNoise) &&
                          distance(mShape, mLastShape) < 0.12f + 1.3f * mShapeNoise;
        mCalm = calm ? mCalm + 1 : 0;
        if (mCalm < 2 && mInPhase < (mOnce ? 4 : mSlow ? 8 : 15))
            return;
        const bool dark = mView.light > 0 && mView.light < DARK;
        if (mRaw < NOTHING && (dark || mView.texture < 3 * PLAIN_TEXTURE)) {
            if (mOnce && !mSmall && mInPhase * mInterval < BRIGHTEN)
                return;
            settle(mNeedSweep || !mGood ? mFar + 12 : mLens, false);
            return;
        }
        /* It can be seen, but it's blurry; or the lens was never right. */
        if (mNeedSweep || close() || (mRaw < NOTHING && !(mOnce && mSmall)) || (!mGood && !mSmall))
            sweep();
        else
            probe((float)mLens, (f + mLast) / 2);
    }

    /*
     * Brief: whether a sweep in the dark has a peak that isn't chance, see FAINT_PEAK.
     * Params: best - the highest value.
     * Returns: true if so.
     */
    bool faint(float best) const {
        if (mCount < 6)
            return false;
        float v[SAMPLES];
        int at = 0;
        for (int i = 0; i < mCount; i++) {
            if (mValue[i] == best)
                at = mAt[i];
            int k = i;
            for (; k > 0 && v[k - 1] > mValue[i]; k--)
                v[k] = v[k - 1];
            v[k] = mValue[i];
        }
        const float half = v[mCount / 2];
        bool beside = false;
        for (int i = 0; i < mCount; i++)
            beside = beside || (mAt[i] != at && abs(mAt[i] - at) < 1.6f * mStep && mValue[i] > FAINT_BESIDE * half);
        return beside && best > (FAINT_PEAK + FAINT_NOISE * mNoise) * half;
    }

    /*
     * Brief: where the lens goes if a sweep has found nothing: back to where it was if that was sharp, but not if it is just as
     *        good at the usual place, where all but close things are sharp. Else it would stay near after a hand was there.
     * Params: none.
     * Returns: lens position.
     */
    int resting() const {
        const int usual = mFar + 12;
        if (!mGood)
            return usual;
        const float here = valueAt(mBefore), there = valueAt(usual);
        return !mOnce && mBefore > mFar + 60 && here > 0 && there > 0.97f * here ? usual : mBefore;
    }

    /* Brief: the sweep's value closest to a place. Params: p - lens position. Returns: the sharpness, 0 if none is near. */
    float valueAt(int p) const {
        int best = -1;
        for (int i = 0; i < mCount; i++)
            if (best < 0 || abs(mAt[i] - p) < abs(mAt[best] - p))
                best = i;
        return best >= 0 && abs(mAt[best] - p) <= mStep ? mValue[best] : 0;
    }

    /*
     * Brief: whether a sweep saw something that is closer than the lens can reach, see ONLY_NEAR.
     * Params: none.
     * Returns: true if so.
     */
    bool beyond() const {
        float sum[3] = { 0, 0, 0 };     /* the closest end, shortly before it, the far half */
        int count[3] = { 0, 0, 0 };
        for (int i = 0; i < mCount; i++) {
            const int d = mHigh - mAt[i], part = d <= 22 ? 0 : d >= 40 && d <= 85 ? 1 : d >= 130 ? 2 : -1;
            if (part >= 0) {
                sum[part] += mValue[i];
                count[part]++;
            }
        }
        if (!count[0] || !count[1] || count[2] < 3)
            return false;
        const float end = sum[0] / count[0], before = sum[1] / count[1], rest = sum[2] / count[2];
        return end - rest > (NEAR_RISE + 3 * mNoise) * rest && end - before > ONLY_NEAR * (end - rest);
    }

    /* Brief: next step of a sweep. Params: f - sharpness; at - lens position of that picture. Returns: nothing. */
    void onSweep(float f, int at) {
        if (mInPhase <= DELAY) {    /* the pictures before the lens arrived */
            if (mInPhase == DELAY)
                go(mLens + (mRest ? -mStep : mStep));
            return;
        }
        /* The middle decides what is close; after a tap the values are those of the place anyway. */
        add(at, mOnce ? f : mMiddle);
        mTop = fmaxf(mTop, mRaw);
        float best, least;
        float p = peak(&best, &least);
        const float now = mOnce ? f : mMiddle;
        const bool clear = best > CLEAR_PEAK * least && steep(p, best);
        const bool passed = clear && now < 0.7f * best && at > p + 1.5f * mStep;
        if (!mRest) {
            /* A peak right at the beginning can be the background, so look on behind it. */
            const bool enough = passed && (mFrom == mLow ? now < 0.4f * best : p > mFrom + 0.5f * mStep);
            if (at < mHigh && !enough) {
                go(mLens + mStep);
                return;
            }
            /* Close to the far end already, there is nothing to find beyond that a look to both sides didn't see. */
            if (!enough && !mBoth && (mOnce ? mFrom > mLow + mStep / 2 : mFrom > mFar + 2.5f * mStep && (best < 1.5f * least || p < mFrom + 0.5f * mStep))) {
                mRest = mBoth = true;       /* nothing there: the other side, back towards the far end */
                mInPhase = 0;
                go((float)(mFrom - mStep));
                return;
            }
        } else {
            const bool seen = clear && now < 0.7f * best && at < p - 1.5f * mStep;
            if (at > mLow && !seen) {
                go(mLens - mStep);
                return;
            }
            /* A peak next to where it began can also be the slope of one on the other side. */
            if (mDown && (!seen || p > mFrom - 1.6f * mStep) && mFrom < mHigh - 3) {
                mBoth = true;
                mDown = mRest = false;      /* nothing farther away: the other side, up to the near end */
                mInPhase = 0;
                mFrom = mFrom + mStep;
                go((float)mFrom);
                return;
            }
        }
        p = closest(&best, &least);
        /* A real peak stands out from everything that isn't near it. */
        float far = 0;
        int count = 0;
        for (int i = 0; i < mCount; i++)
            if (fabsf(mAt[i] - p) > 2 * PEAK_WIDTH) {
                far += mValue[i];
                count++;
            }
        /* After a tap the lens is usually right already, and the brightness changes with the search. */
        const bool weak = mView.light > 0 && (mView.light < DARK || mTop < WEAK);
        const bool nothing = !(weak && faint(best)) && (best < (weak ? DARK_PEAK : (mOnce ? 1.2f : 1.1f) + 2 * mNoise) * least ||
                                                        (count && far / count > (mOnce ? 0.9f : 0.92f) * best));
        if ((p < 0 || (nothing && !mInside)) && beyond()) {
            settle((float)mHigh);
            return;
        }
        if (p < 0 || (nothing && !mInside)) {
            /* Nothing to focus on. */
            mBare = mView.texture >= 0 && mView.texture < PLAIN_TEXTURE && mView.around < PLAIN_TEXTURE;
            settle(resting(), false);
            return;
        }
        probe(p, 0);
    }

    /* Brief: next step of a probe. Params: f - sharpness; at - lens position of that picture. Returns: nothing. */
    void onProbe(float f, int at) {
        if (mInPhase <= DELAY || at != mLens)
            return;
        mSum += f;
        /* Noise needs more pictures for the same certainty. */
        if (++mSeen < (mSlow && !mOnce ? 1 : 2) + (mNoise > 0.02f) + (mNoise > 0.045f))
            return;
        add(at, mSum / mSeen);
        mSum = 0;
        mSeen = 0;
        mInPhase = 0;
        if (++mSide < 3) {
            /* First up, then down. */
            go(mSide == 1 ? mBase + PROBE_STEP : mBase - PROBE_STEP);
            if (mLens != at)
                return;
        }
        float here = 0, up = 0, down = 0;
        for (int i = 0; i < mCount; i++) {
            if (mAt[i] == mBase)
                here = mValue[i];
            else if (mAt[i] > mBase)
                up = mValue[i];
            else
                down = mValue[i];
        }
        mRound++;
        float best, least;
        float p = peak(&best, &least);
        const float side = fmaxf(up, down);
        /* If the three values bend like a peak does, it can be calculated even if it is a little beside them. */
        const float bend = up > 0 && down > 0 ? 2 * logf(here) - logf(up) - logf(down) : 0;
        const float beside = bend > BEND + mNoise ? PROBE_STEP / 2.0f * logf(up / down) / bend : 1000;
        if (fabsf(beside) < 1.3f * PROBE_STEP)
            p = mBase + beside;
        if (mSmall && mRound == 1) {
            /* How much sharper than here it would be at the peak, as far as the three values tell. */
            const float gain = fabsf(beside) < 1.3f * PROBE_STEP ? expf(bend / 2 * beside * beside / (PROBE_STEP * PROBE_STEP)) : side / here;
            if (gain < WORTH_IT + mNoise) {
                /*
                 * It only looked like a small change, but where there was a clear peak, all three values are nearly the
                 * same now: something else is there, far from sharp. What is blurry and has strong edges can be as "sharp" as
                 * something fine was. The values jitter, so that needs a second look.
                 */
                const bool known = !mOnce && !mBare && up > 0 && down > 0 && mBend > REAL_BEND;
                if (known && !mDoubt && bend < fmaxf(DOUBT_BEND * mBend, REAL_BEND + mNoise)) {
                    mDoubt = true;
                    mDoubtBend = bend;
                    mRound = 0;
                    probe((float)mBase, 0);
                    return;
                }
                if (known && mDoubt && (bend + mDoubtBend) / 2 < fmaxf(LOST_BEND * mBend, 0.8f * REAL_BEND)) {
                    mSmall = false;
                    sweep();
                    return;
                }
                mPatience = fminf(LAST_LOOK, 2 * mPatience);
                settle((float)mBase, mFound);
                return;
            }
            mPatience = FIRST_LOOK;
        }
        /* Where nothing was searched before, noise also has a highest value. */
        const bool real = mSwept || mRound > 1 || bend > (mOnce ? ONCE_BEND : REAL_BEND) + REAL_NOISE * mNoise;
        const bool peaked = real && (here >= side * (1 - SAME) || fabsf(beside) < 1.3f * PROBE_STEP);
        const bool plain = mView.texture >= 0 && mView.texture < PLAIN_TEXTURE && mView.around < PLAIN_TEXTURE;
        const bool alike = best < fminf(least, mLeast) * ((mOnce ? ONCE_CLIMB : PLAIN) + 1.5f * mNoise) || (!real && here >= side * (1 - SAME));
        const bool first = !mSwept && mRound == 1, poor = mOnce && first && here < HALF_AS_SHARP * PLACE_AREA * mWhole;
        /* One side is clearly sharper and the other one less: that way it goes, unless there is so little that it's chance. */
        const bool slope = mOnce && first && here > HALF_AS_SHARP / 2 * PLACE_AREA * mWhole && side > (ONCE_CLIMB + 2 * mNoise) * least && here > least && here < side;
        if (!mSwept && alike && (mSmall || (mGood && plain && mBare && !mOnce))) {
            /*
             * Something plain where a search found nothing already: another one would only make the picture jump. The first
             * one is needed, as the exposure control's coarse look doesn't tell a wall from cloth, small letters, or
             * something near that is very blurry. After a tap it is always searched: somebody wants it sharp.
             */
            settle((float)mBase, false);
            return;
        }
        if (!mSwept && !slope && ((alike && !(mOnce && first && real)) || poor)) {
            /* Everything looks alike: the peak is far away, or there is nothing to see. */
            sweep();
            return;
        }
        if (!mOnce && mSwept && mBase > mFar + 60 && up > 0 && down > 0 && bend < BEND && here < side * (1 + SAME)) {
            /* The sweep pointed here, near, but all three values are the same: no peak, somebody has moved. */
            settle(mFar + 12, false);
            return;
        }
        if ((peaked && !poor) || mRound >= ROUNDS || (mOnce && (mSwept || mRound > 1))) {
            if (!peaked && bend > BEND)     /* once: no second look, a good guess has to do */
                p = mBase + (up > down ? 1.4f : -1.4f) * PROBE_STEP;
            mBend = peaked ? fmaxf(0, bend) : 0;
            settle(p);
            return;
        }
        enter(CLIMB);
        mWay = up > down ? 1 : -1;
        go(mBase + mWay * (PROBE_STEP + CLIMB_MOST / 2));
    }

    /* Brief: next step of a climb. Params: f - sharpness; at - lens position of that picture. Returns: nothing. */
    void onClimb(float f, int at) {
        if (mInPhase <= DELAY)
            return;
        add(at, f);
        float best, least;
        const float p = peak(&best, &least);
        const float past = (at - p) * mWay;
        mCalm = f < 0.97f * best ? mCalm + 1 : 0;
        const bool end = at == (mWay > 0 ? mHigh : mLow);
        if (end || (past > 0 && (f < 0.88f * best || mCalm >= 2))) {
            probe(p, 0);
            return;
        }
        /* The steeper it gets sharper, the farther the peak is. */
        int from = 0;
        for (int i = 1; i < mCount; i++)
            if (mAt[i] != at && abs(mAt[i] - at) < abs(mAt[from] - at))
                from = i;
        const float way = (float)(at - mAt[from]) * mWay;
        const float slope = way > 0 ? logf(f / mValue[from]) / way : 0;
        const float left = slope * PEAK_WIDTH * PEAK_WIDTH - (mLens - at) * mWay;
        float step = left / 2;
        if (best < 1.2f * least)
            step = CLIMB_MOST;      /* still in the plain */
        go(mLens + mWay * fmaxf(CLIMB_LEAST, fminf(CLIMB_MOST, step)));
    }

    /* Brief: arrived: remember how it looks here. Params: f - sharpness; at - lens position. Returns: nothing. */
    void onSettle(float f, int at) {
        if (mInPhase <= DELAY + 1 || at != mLens)
            return;
        mSum += f;
        if (++mSeen < 3)
            return;
        if (mDisturbed && mAgain < 2) {
            mDisturbed = false;
            mAgain++;
            wait();
            return;
        }
        mDisturbed = false;
        mAgain = 0;
        mReference = mSum / mSeen;
        mSmooth = mReference;
        mMiddleReference = mMiddle;
        if (!mSmall) {
            mPatience = FIRST_LOOK;
            mCaution = abs(mLens - mFromLens) <= SAME_PLACE ? fminf(LAST_CHANGE, 3 * mCaution) : FIRST_CHANGE;
        }
        for (int i = 0; i < CELLS; i++)
            mReferenceShape[i] = mShape[i];
        enter(WATCH);
        mTurned = false;
        mMoved = 0;
        mOther = 0;
        mResting = 0;
    }

    /*
     * Brief: after a tap the lens stays where it is, until the app lets go of the place some seconds later. But if the phone has been turned
     *        to something else meanwhile, the place shows that, and it is searched there as soon as the picture is calm.
     * Params: f - sharpness; r - the same as a share of that when the lens settled, without the jitter.
     * Returns: nothing.
     */
    void onTurned(float f, float r) {
        const float d = distance(mShape, mReferenceShape);
        const bool other = r < 0.6f - mNoise || r > 1.6f + mNoise || d > TURNED + 1.5f * mShapeNoise;
        mCalm = other ? mCalm + 1 : 0;
        if (mCalm >= 5)
            mTurned = true;
        if (!mTurned)
            return;
        const bool rest = fabsf(f / mLast - 1) < 0.05f + 1.5f * mNoise && distance(mShape, mLastShape) < 0.15f + 1.3f * mShapeNoise;
        mResting = rest ? mResting + 1 : 0;
        if (mResting < 4 || mRaw < NOTHING)
            return;
        mGood = false;      /* it was right for what was there before */
        mSilent = true;
        wait();
    }

    /* Brief: stay until the scene has changed for a few pictures. Params: f - sharpness. Returns: nothing. */
    void onWatch(float f) {
        mSmooth += (f - mSmooth) * 0.25f;   /* single pictures jitter */
        if (!mOnce)
            mWhole = mFound ? mSmooth : 1e30f;
        const float r = mSmooth / mReference;
        if (mOnce)
            onTurned(f, r);
        if (mOnce || mRaw < NOTHING)
            return;
        /* Nothing was found, but maybe the picture moved at the wrong moment. */
        const bool plain = mView.texture >= 0 && mView.texture < PLAIN_TEXTURE && mView.around < PLAIN_TEXTURE;
        if (!mGood && mTries < (plain ? TRIES_PLAIN : TRIES) && mInPhase * mInterval > FIRST_LOOK * (1 << mTries)) {
            mTries++;
            wait();
            return;
        }
        const float d = distance(mShape, mReferenceShape);
        const bool changed = r < 0.72f - mNoise || r > 1.4f + mNoise || d > 0.45f + mShapeNoise;
        mCalm = changed ? mCalm + 1 : 0;
        /* at once if it's another place */
        const bool other = d > OTHER + 1.5f * mShapeNoise || r < OTHER_SHARP - mNoise;
        mOther = other ? mOther + 1 : 0;
        if ((mCalm >= 6 && mInPhase * mInterval > mCaution) || (mCalm >= 2 && d > 0.9f + mShapeNoise) ||
                (mOther >= 8 && mInPhase * mInterval > LATEST_OTHER)) {
            mLooked = false;
            mTries = 0;
            wait();
            return;
        }
        /*
         * A little closer or farther only makes the picture a little blurry. So look again when something has changed a
         * bit and the picture has come to rest, but not all the time.
         */
        mMoved = r < 0.9f - mNoise || r > 1.15f + mNoise || d > 0.25f + 1.3f * mShapeNoise ? mMoved + 1 : 0;
        const bool rest = fabsf(f / mLast - 1) < 0.03f + 1.5f * mNoise && distance(mShape, mLastShape) < 0.1f + 1.3f * mShapeNoise;
        mResting = rest ? mResting + 1 : 0;
        if (mMoved >= 8 && mResting >= 5 && mInPhase * mInterval > mPatience) {
            wait(true);
            return;
        }
        /* Something came close and the lens looks past it. If it wasn't found, don't try it over and over. */
        mPast2 = close() && mResting >= 2 ? mPast2 + 1 : 0;
        if (mPast2 >= 6 && !mLooked) {
            mLooked = true;
            wait();
        }
    }

    int mLow = 0, mHigh = 0, mFar = 0, mLens = 0;
    int mHistory[HISTORY] = {};             /* lens position after each of the last pictures */
    int mPictures = 0, mInPhase = 0;
    float mInterval = 0.033f;               /* seconds between two pictures */
    bool mSlow = false;                     /* few pictures per second */
    int mStep = SWEEP_STEP;
    Phase mPhase = WAIT;
    bool mNeedSweep = false, mSwept = false, mOnce = false, mFound = false;
    bool mGood = false;                     /* the lens is where the last search found something sharp */
    int mTries = 0;                         /* watching: searches since nothing was found */
    int mSweeps = 0, mRound = 0, mBefore = 0;
    int mCalm = 0;                          /* pictures in a row: calm, changed or worse, depending on the phase */
    int mMoved = 0, mResting = 0;           /* watching: pictures in a row that differ a bit from the first, or are calm */
    int mOther = 0;                         /* the same: that show something else altogether */
    View mView;
    float mRaw = 0, mMiddle = 0;            /* sharpness with its brightness; of the middle only, without */
    float mTop = 0;                         /* the highest mRaw of a sweep */
    bool mBlurryMiddle = false, mLooked = false;
    int mPast2 = 0;                         /* watching: pictures in a row with something close in the middle */
    float mMiddleReference = 0;             /* sharpness of the middle where the lens settled */
    float mNoise = 0.01f, mShapeNoise = 0.05f;  /* how much sharpness and its distribution jitter from picture to picture */
    float mSmooth = 0;                      /* watching: the sharpness without the jitter */
    float mPatience = FIRST_LOOK;           /* seconds until a small change may start a search */
    float mSearchLight = 0;                 /* the light when the search began */
    bool mDisturbed = false;                /* it has changed a lot since */
    int mAgain = 0;                         /* searches in a row that had to be done again because of that */
    bool mDoubt = false;                    /* the peak may be gone: this is the second look */
    float mDoubtBend = 0;                   /* how much the values bent at the first */
    float mLeast = 1e30f;                   /* the lowest sharpness since the search began */
    float mWhole = 1e30f;                   /* sharpness of the whole picture when it was last in focus, huge if it wasn't */
    bool mInside = false;                   /* closest() has chosen a peak though the values are higher at the closest end */
    float mBend = 0;                        /* how much the values bent at the last peak, 0 if that isn't known */
    bool mBare = false;                     /* the last full search saw something plain and found nothing there */
    bool mSmall = false;                    /* the search is for a small change */
    bool mQuick = false;                    /* it only has to look like one, see again() */
    bool mTurned = false;                   /* watching after a tap: the place shows something else now */
    bool mSilent = false;                   /* the search after that, which nobody has asked for */
    float mCaution = FIRST_CHANGE;          /* seconds until a bigger change may start one */
    int mFromLens = 0;                      /* where the lens was before it */
    int mFrom = 0;                          /* where a sweep began, and whether it is at its second part */
    bool mRest = false;
    bool mDown = false, mBoth = false;      /* it began towards the far end; both sides have been looked at */
    float mLast = 1, mReference = 0;
    float mPast[HISTORY] = {};              /* sharpness of the last pictures */
    float mShape[CELLS] = {}, mLastShape[CELLS] = {}, mReferenceShape[CELLS] = {};
    int mAt[SAMPLES] = {};                  /* samples: lens position and sharpness */
    float mValue[SAMPLES] = {};
    int mCount = 0;
    int mBase = 0, mSide = 0, mSeen = 0, mWay = 1;
    float mSum = 0;
};
